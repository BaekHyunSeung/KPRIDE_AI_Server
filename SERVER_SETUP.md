# AI 서버 Jetson 설치 가이드

다른 Jetson에 낙상 감지 AI 서버를 올릴 때 이 문서 순서대로 진행한다. DB만 Docker로 켜고, 서버와 TensorRT 추론은 Jetson에서 직접 실행한다.

이번 연구실 Jetson에서 확인된 환경은 아래와 같다. 다른 장비도 같은 계열이면 이 절차를 그대로 쓰면 된다.

| 항목 | 확인된 값 |
| --- | --- |
| 보드 | Jetson Orin |
| Python | 시스템 기본이 3.12여도, 서버는 **3.10**으로 실행 |
| TensorRT | 8.6.2 (`python3-libnvinfer`) |
| 구성 | PostgreSQL만 Docker, 서버는 가상환경에서 직접 실행 |
| Docker | 일반 계정. `sudo docker`로 빌드하지 않는다 |

서버 전체를 Docker로 올리는 작업은 모델 입출력과 서버 기동이 확인된 뒤에 한다.

## 0. 준비물

| 항목 | 설명 |
| --- | --- |
| Jetson | JetPack 6.x Orin. 서버, DB, 추론이 모두 여기서 실행된다. |
| 네트워크 | Jetson과 엣지(라즈베리파이)가 서로 접속할 수 있어야 한다. 유선으로 같은 공유기에 물려도 된다. |
| 엣지 기기 정보 | 엣지의 `device_id`와 공개키. 공개키는 Jetson이 아니라 엣지에 있다. |
| 저장소 | `https://github.com/BaekHyunSeung/KPRIDE_AI_Server` |

서버 코드는 `ai_server` 패키지를 불러오므로, **폴더 이름이 반드시 `ai_server`여야 한다.** 아래 명령은 모두 해당 Jetson 터미널에서 실행한다.

## 1. Jetson 상태 확인

```shell
cat /etc/nv_tegra_release
df -h ~
hostname -I
python3 --version
python3.10 --version
```

- `R36`으로 시작하면 JetPack 6이다.
- `hostname -I`의 주소가 엣지에 넣을 서버 IP다.
- `python3`가 3.12여도 된다. 이후 가상환경은 `python3.10`으로 만든다.

## 2. Docker 준비

DB 컨테이너만 Docker로 실행한다. 서버 이미지는 빌드하지 않는다.

### 2.1 설치 확인

```shell
docker --version
docker compose version
```

버전이 나오면 2.2로 간다. 없으면 설치한다.

```shell
sudo apt update
sudo apt install -y docker.io docker-compose-v2
```

### 2.2 Docker 서비스 켜기

```shell
sudo systemctl enable --now docker
sudo systemctl status docker
```

`Active: active (running)`이면 정상이다.

### 2.3 일반 계정으로 Docker 쓰기

그룹 추가에만 `sudo`를 쓴다. 이후 `docker compose`는 `sudo` 없이 실행한다.

```shell
sudo usermod -aG docker $USER
```

SSH를 끊고 다시 접속한 뒤 확인한다.

```shell
groups
docker ps
```

`groups`에 `docker`가 있고 `docker ps`가 `sudo` 없이 되면 된다.

## 3. 서버 코드 받기

```shell
cd ~
git clone https://github.com/BaekHyunSeung/KPRIDE_AI_Server.git ai_server
cd ai_server
ls
ls models
```

`ls`에 `docker-compose.yml`, `main.py`, `models`가 있어야 한다. `models/`에는 아래 세 파일이 있다.

```text
ctr_gcn_binary.onnx
ctr_gcn_binary.onnx.data
ctr_gcn_binary_fp16.engine
```

저장소의 `.engine`은 다른 장비에서 만든 파일일 수 있다. **각 Jetson에서 엔진을 다시 만든다.** 다른 Jetson의 엔진 파일을 복사해 쓰지 않는다.

이미 예전 코드를 받아 둔 장비가 있으면 폴더를 지우고 다시 받는다. 이때 `.env`도 함께 사라지므로 다시 만들어야 한다.

```shell
cd ~
rm -rf ~/ai_server
git clone https://github.com/BaekHyunSeung/KPRIDE_AI_Server.git ai_server
```

## 4. 설정 파일 만들기

```shell
cd ~/ai_server
cp .env.example .env
nano .env
```

아래처럼 맞춘다. `POSTGRES_PASSWORD`와 `DATABASE_URL`의 비밀번호는 같아야 한다. 비밀번호는 영문과 숫자만 쓴다.

```ini
APP_HOST=0.0.0.0
GRPC_HOST=0.0.0.0
POSTGRES_PASSWORD=원하는비밀번호
DATABASE_URL=postgresql://kpride:원하는비밀번호@127.0.0.1:5432/kpride
```

저장은 `Ctrl+O`, `Enter`, 종료는 `Ctrl+X`다. `.env`는 Git에 올리지 않는다.

## 5. DB 실행

서버 이미지를 빌드하지 않는다. PostgreSQL 공식 이미지를 받아 DB만 켠다.

```shell
cd ~/ai_server
docker compose up -d
docker compose ps
```

처음이면 이미지 다운로드에 시간이 걸릴 수 있다. `db`가 `healthy`이면 정상이다. DB 포트는 그 Jetson 안의 `127.0.0.1:5432`에만 열린다.

`--build`는 필요 없다. `docker compose up -d --build`로 서버까지 올리지 않는다.

## 6. 서버 직접 실행

### 6.1 필요한 프로그램 설치

가상환경보다 **먼저** 설치한다. `python3-venv`가 없으면 가상환경을 만들 수 없고, TensorRT는 JetPack 패키지로 들어온다.

```shell
sudo apt update
sudo apt install -y python3.10-venv python3-pip python3-libnvinfer
```

### 6.2 가상환경 설정

Jetson의 `python3`가 3.12이면 TensorRT를 불러오지 못한다. TensorRT Python 모듈은 `/usr/lib/python3.10/dist-packages/tensorrt`에 있다. 가상환경은 반드시 `python3.10`과 `--system-site-packages`로 만든다.

```shell
cd ~
python3.10 -m venv --system-site-packages ai_server/.venv
source ai_server/.venv/bin/activate
python --version
pip install -r ai_server/requirements.txt
python -c "import tensorrt; print(tensorrt.__version__)"
```

정상일 때:

```text
Python 3.10.12
8.6.2
```

`pip` 설치 중 `ultralytics`, `cudf` 관련 빨간 경고가 나와도, `Successfully installed`가 있으면 서버 패키지 설치는 된 것이다. 그 경고는 Jetson에 원래 있던 다른 패키지 이야기다.

`No module named 'tensorrt'`가 나오면 가상환경이 3.12로 만들어진 것이다. 지우고 3.10으로 다시 만든다.

```shell
deactivate
rm -rf ~/ai_server/.venv
```

이후 터미널을 새로 열 때마다 아래를 다시 실행한다.

```shell
source ~/ai_server/.venv/bin/activate
```

현재 위치가 `~/ai_server`이면 `source .venv/bin/activate`를 쓴다. `source ai_server/.venv/bin/activate`는 `~`에서만 맞다.

### 6.3 엔진 생성과 모델 입출력 확인

```shell
cd ~/ai_server
/usr/src/tensorrt/bin/trtexec --onnx=models/ctr_gcn_binary.onnx --saveEngine=models/ctr_gcn_binary_fp16.engine --fp16
```

몇 분 걸릴 수 있다. 중간에 `Model parse passed`가 나오고, 끝나면 `[I] PASSED`가 보여야 한다. 입력은 `input`, 출력은 `logits`다.

`INT64 weights`나 `Timing cache` 경고는 무시해도 된다. `GEMM must have 2D inputs`가 나오면 저장소 ONNX가 이 Jetson TensorRT와 맞지 않는 것이다. 현재 저장소 모델은 TensorRT 8.6에서 엔진이 만들어지도록 맞춰져 있다.

### 6.4 서버 실행

서버는 반드시 `ai_server`의 **상위 폴더**에서 실행한다.

```shell
cd ~
source ai_server/.venv/bin/activate
python -m ai_server.main
```

정상이면 아래가 나온다.

```text
AI server started (gRPC 0.0.0.0:50051, 0 registered devices)
Uvicorn running on http://0.0.0.0:8000
```

이 로그가 보이면 DB 연결과 엔진 로드가 끝난 것이다. 엔진을 못 읽으면 여기서 종료된다. 서버는 이 터미널에서 계속 실행된다. 종료는 `Ctrl+C`다.

## 7. 실행 확인

서버 터미널은 그대로 두고, 다른 터미널에서 확인한다.

```shell
curl http://127.0.0.1:8000/health
```

`{"status":"ok"}`이면 HTTP도 열린 것이다. `0 registered devices`는 아직 엣지를 등록하지 않았다는 뜻이다.

## 8. 엣지 기기 등록

공개키는 서버가 아니라 **엣지**에 있다.

엣지에서:

```shell
cat keys/edge.pub
cat config/devices.conf
```

- `keys/edge.pub`: 공개키 16진수 64자리
- `config/devices.conf`: `device_id`와 공개키

파일이 없으면 엣지에서 키를 만든다.

```shell
./build/bhoaneyes_keygen \
  --private-key-out keys/edge.key \
  --public-key-out keys/edge.pub \
  --registry-line-out config/devices.conf
```

`keys/edge.key`는 개인키이므로 서버로 복사하지 않는다.

서버 Jetson에서:

```shell
cd ~/ai_server
docker compose exec db psql -U kpride -d kpride
```

```sql
INSERT INTO devices (device_id, public_key, name)
VALUES ('<device_id>', decode('<공개키 16진수 64자리>', 'hex'), 'living-room');

SELECT device_id, name, is_active FROM devices;
```

`psql`은 `\q`로 나간다. 등록은 서버를 재시작하지 않아도 적용된다.

기기를 막으려면:

```sql
UPDATE devices SET is_active = false WHERE device_id = '<device_id>';
```

## 9. 엣지 연결

엣지에서 서버 주소를 그 Jetson IP와 포트로 지정한다.

```text
<Jetson IP>:50051
```

서버는 30fps 기준이므로 엣지는 `--fps 30`으로 실행한다. 현재 엣지 기본값은 60fps다.

연결되면 서버 로그에 추론 결과가 나온다.

```text
device=<device_id> ts=<촬영 시각> p_fall=0.123 streak=0/3
```

사람이 화면에 들어온 뒤 약 2초가 지나야 첫 결과가 나온다. 결과는 현재 로그로만 남는다.

## 10. 다른 Jetson에 다시 올릴 때

장비마다 아래를 새로 한다.

1. 코드 클론
2. 그 장비의 `.env` 작성
3. DB 컨테이너 실행
4. Python 3.10 가상환경 생성
5. **그 장비에서** TensorRT 엔진 재생성
6. 서버 실행
7. 엣지 기기 등록

복사하면 안 되는 것:

- 다른 Jetson에서 만든 `.engine`
- 다른 장비의 `.env`
- 엣지 개인키 `keys/edge.key`

DB 데이터는 장비마다 Docker 볼륨에 따로 생긴다. 한 Jetson에 등록한 기기는 다른 Jetson DB에 자동으로 넘어가지 않는다.

## 11. 운영 명령

```shell
cd ~/ai_server

docker compose ps
docker compose restart db
docker compose down
docker compose up -d
docker compose exec db psql -U kpride -d kpride
```

서버 중지는 서버를 실행한 터미널에서 `Ctrl+C`다. Jetson을 재부팅하면 DB는 다시 켜질 수 있지만, 서버는 다시 직접 실행해야 한다.

DB 데이터까지 지울 때만 아래를 쓴다. 등록한 기기도 사라진다.

```shell
docker compose down -v
```

## 12. 문제 해결

| 증상 | 원인과 해결 |
| --- | --- |
| `source ai_server/.venv/bin/activate: No such file` | 현재 폴더가 `~/ai_server`다. `source .venv/bin/activate`를 쓰거나 `cd ~` 후 실행한다. |
| `No module named 'tensorrt'` | 가상환경이 Python 3.12로 만들어졌다. 6.2절처럼 `python3.10`으로 다시 만든다. |
| `python3.10 -m venv` 실패 | `python3.10-venv`가 없다. 6.1절을 진행한다. |
| `GEMM must have 2D inputs` | ONNX opset이 이 TensorRT와 맞지 않는다. 저장소 최신 모델을 받고 엔진을 다시 만든다. |
| `cannot load ... engine` | 엔진이 없거나 다른 장비 엔진이다. 6.3절처럼 이 Jetson에서 다시 만든다. |
| `No module named 'ai_server'` | `~/ai_server` 안에서 실행했다. `cd ~` 후 `python -m ai_server.main`으로 실행한다. |
| `permission denied` while connecting to Docker | `docker` 그룹 추가 후 다시 로그인하지 않았다. 2.3절을 진행한다. |
| `password authentication failed` | `.env`의 두 비밀번호가 다르거나, DB를 만든 뒤 비밀번호를 바꿨다. |
| 엣지 Handshake 실패 `unknown device` | 그 Jetson DB에 기기가 없다. 8장을 진행한다. |
| 추론 결과가 없음 | 사람 프레임 60개가 필요하다. 엣지가 `--fps 30`인지, 사람이 보이는지 확인한다. |

## 13. 실행 순서 요약

1. Jetson 버전, IP, `python3.10`을 확인한다.
2. Docker를 켜고 계정을 `docker` 그룹에 넣은 뒤 다시 로그인한다.
3. 저장소를 `~/ai_server`로 받는다.
4. `.env`를 만들고 비밀번호와 `0.0.0.0` 수신 주소를 넣는다.
5. `docker compose up -d`로 DB만 켠다.
6. `python3.10` 가상환경을 만들고 TensorRT import를 확인한다.
7. 그 Jetson에서 `trtexec`로 엔진을 만들고 `[I] PASSED`를 확인한다.
8. `cd ~` 후 `python -m ai_server.main`으로 서버를 켠다.
9. `/health`를 확인한다.
10. 엣지의 `device_id`와 공개키를 DB에 등록한다.
11. 엣지를 `<Jetson IP>:50051`, `--fps 30`으로 연결한다.
12. 서버 로그에서 `p_fall`을 확인한다.
