# AI 서버 Jetson 설치 가이드

다른 Jetson에 낙상 감지 AI 서버를 올릴 때 이 문서 순서대로 진행한다. DB만 Docker로 켜고, 서버와 TensorRT 추론은 Jetson에서 직접 실행한다.

이번 연구실 Jetson에서 확인된 환경은 아래와 같다. 다른 장비도 같은 계열이면 이 절차를 그대로 쓰면 된다.

| 항목 | 확인된 값 |
| --- | --- |
| 보드 | Jetson Orin |
| Python | 시스템 기본이 3.12여도, 서버는 **3.10**으로 실행 |
| TensorRT | 8.6.2 (`python3-libnvinfer`) |
| 구성 | PostgreSQL만 Docker, 서버는 가상환경에서 직접 실행 |
| Docker | 일반 계정. `sudo docker`로 실행하지 않는다 |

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

### 7.1 엣지 프레임 속도를 서버에 맞춘다

서버는 **1초에 30장**이 들어온다고 보고 낙상을 판단한다. 모델에 넣는 한 구간은 **60프레임**이고, 30fps이면 이 구간이 **2초**다. 이후에는 15프레임, 즉 0.5초마다 다음 결과를 낸다.

엣지 프로그램 `bhoaneyes_edge`의 카메라 기본값은 **60fps**다. 기본값 그대로 보내면 서버는 60장을 1초 분량으로 받는다. 동작 속도가 학습 때와 달라지므로, 연결할 때 반드시 `--fps 30`을 붙인다.

| 항목 | 서버가 기대하는 값 | 엣지 기본값 | 맞추는 방법 |
| --- | --- | --- | --- |
| 카메라 프레임 속도 | 30fps | 60fps | 실행 시 `--fps 30` |
| 모델 입력 길이 | 사람 프레임 60장 | 배치는 보통 30장씩 전송 | 서버가 큐에서 60장을 모은다. 배치 크기는 그대로 둬도 된다 |
| 첫 결과까지 | 사람이 보인 뒤 약 2초 | - | 30fps로 보내야 2초가 맞다 |

확인할 내용:

1. 엣지 실행 명령에 `--fps 30`이 있는지 본다.
2. 엣지 시작 로그에 `camera started ... @30fps`가 보이는지 본다.
3. 서버는 배치를 받을 때마다 `received batch ...`를 남긴다. 30fps이고 배치가 30장이면 대략 1초에 한 줄이다.

배치 크기 `--batch-frames`는 기본 30을 유지해도 된다. 서버는 배치가 몇 장이든 사람 프레임 60장이 모이면 추론한다.

## 8. 엣지 기기 등록

서버는 미리 등록된 기기만 받는다. 등록은 “이 라즈베리파이가 우리 장비가 맞다”고 서버 DB에 적어 두는 작업이다. 등록하지 않으면 엣지가 연결을 시도해도 서버가 `unknown device`로 거절한다.

### 8.1 등록에 필요한 값

등록에는 값 두 개가 필요하다. 둘 다 **엣지(라즈베리파이)** 에 있다. Jetson에서 키를 만들지 않는다.

| 값 | 무엇인가 | 어디에 있나 | 서버에 넣나 |
| --- | --- | --- | --- |
| `device_id` | 이 엣지를 구분하는 이름. `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` 형태의 UUID | 엣지의 `config/devices.conf` 첫 칸 | 넣는다 |
| 공개키 | 이 기기가 보낸 데이터가 맞는지 서버가 확인하는 열쇠. 16진수 64자리 | 엣지의 `keys/edge.pub`, 또는 `devices.conf` 둘째 칸 | 넣는다 |
| 개인키 | 엣지가 서명할 때 쓰는 비밀 열쇠. 16진수 64자리 | 엣지의 `keys/edge.key` | **넣지 않는다. 파이 밖으로 복사하지 않는다** |

공개키는 이미 16진수다. Base64로 바꾸지 않는다.

`device_id`와 공개키는 한 쌍이다. 다른 기기의 공개키를 넣으면 서명이 맞지 않아 Handshake가 실패한다.

### 8.2 엣지에서 값 확인

라즈베리파이에서, 엣지 프로그램이 있는 폴더로 이동한 뒤 실행한다.

```shell
cat config/devices.conf
cat keys/edge.pub
```

`devices.conf`는 아래처럼 한 줄이다. 앞이 `device_id`, 뒤가 공개키다.

```text
0193a0c0-7b2e-7c11-8d44-1a2b3c4d5e6f a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00
```

`keys/edge.pub`에는 공개키만 있다.

```text
a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00
```

위 두 값은 설명용 예시다. 실제 등록에는 그 파이에서 읽은 값을 넣는다.

파일이 없으면 그 파이에서 키를 만든다. 이미 키가 있으면 다시 만들지 않는다. 다시 만들면 `device_id`와 키가 바뀌므로 서버에도 새 값을 다시 등록해야 한다.

```shell
./build/bhoaneyes_keygen \
  --private-key-out keys/edge.key \
  --public-key-out keys/edge.pub \
  --registry-line-out config/devices.conf
```

실행하면 화면에 `device_id`와 `public_key`가 나온다. 이 두 값을 메모한다. `private_key`는 메모하거나 서버로 옮기지 않는다.

### 8.3 Jetson DB에 넣기

서버 Jetson에서 DB 화면을 연다. 서버 프로그램이 켜져 있어도 된다.

```shell
cd ~/ai_server
docker compose exec db psql -U kpride -d kpride
```

프롬프트가 `kpride=#`로 바뀌면 SQL을 입력할 수 있는 상태다.

아래 두 곳을 8.2에서 확인한 실제 값으로 바꾼 뒤 실행한다.

- `<device_id>`: 파이의 UUID. 소문자 그대로, 따옴표 안에 넣는다.
- `<64자리 16진수 공개키>`: 파이의 공개키. 따옴표 안에 넣는다. 앞에 `decode(`, 뒤에 `, 'hex')`가 있어야 한다.

```sql
INSERT INTO devices (device_id, public_key, name)
VALUES ('0193a0c0-7b2e-7c11-8d44-1a2b3c4d5e6f', decode('a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00', 'hex'), 'living-room');
```

`living-room`은 사람이 알아보기 위한 이름이다. 원하는 이름으로 바꿔도 된다.

입력이 성공하면 `INSERT 0 1`이 나온다. 이어서 등록 여부를 확인한다.

```sql
SELECT device_id, name, is_active FROM devices;
```

방금 넣은 `device_id`가 보이고 `is_active`가 `t`이면 등록된 것이다. 확인이 끝나면 `\q`를 입력해 DB 화면에서 나간다.

등록은 서버를 재시작하지 않아도 바로 적용된다. 서버를 다시 켜면 시작 로그의 `registered devices` 숫자가 1 이상으로 바뀐다.

### 8.4 등록이 안 될 때

| 화면 메시지 | 의미 | 할 일 |
| --- | --- | --- |
| `INSERT 0 1` | 등록 성공 | 9장으로 가서 엣지를 연결한다 |
| `duplicate key` / `already exists` | 같은 `device_id`나 같은 공개키가 이미 있다 | `SELECT`로 기존 값을 확인한다. 같은 파이면 다시 넣지 않아도 된다 |
| `invalid input syntax for type uuid` | `device_id` 형식이 틀렸다 | 하이픈이 있는 UUID인지, 공개키를 `device_id` 자리에 넣지 않았는지 본다 |
| `public_key` 길이 오류 | 공개키가 64자리 16진수가 아니다 | `keys/edge.pub` 값을 다시 복사한다. 빈칸이나 줄바꿈이 들어가지 않게 한다 |

기기를 더 이상 받지 않으려면:

```sql
UPDATE devices SET is_active = false WHERE device_id = '<device_id>';
```

## 9. 엣지 연결

엣지에서 서버 주소를 그 Jetson IP와 포트로 지정한다.

```text
<Jetson IP>:50051
```

7.1절대로 `--fps 30`을 붙인다. 예시는 아래와 같다. 경로는 그 파이의 실제 위치에 맞춘다.

```shell
./build/bhoaneyes_edge \
  --server <Jetson IP>:50051 \
  --device-id <8.2에서 확인한 device_id> \
  --private-key keys/edge.key \
  --model models/yolov8.hef \
  --fps 30
```

연결되면 서버 로그에 수신 기록과 추론 결과가 나온다.

```text
received batch device=<device_id> seq=<batch_seq> id=<batch_id> frames=30
device=<device_id> ts=<촬영 시각> p_fall=0.123 streak=0/3 latency_ms=12.40
```

사람이 화면에 들어온 뒤 약 2초가 지나야 첫 결과가 나온다. `latency_ms`는 그 구간의 마지막 프레임을 서버가 받은 뒤 결과가 나오기까지의 시간이다. 결과는 현재 로그로만 남는다.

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
| 엣지 Handshake 실패 `unknown device` | 그 Jetson DB에 기기가 없다. 8장 순서대로 `device_id`와 공개키를 등록한다. |
| 엣지 Handshake 실패 `handshake timestamp outside allowed range` | 파이와 Jetson 시계가 60초 넘게 차이 난다. 두 장비 시각을 맞춘다. |
| 서버에 `received batch`가 없음 | 엣지가 이 Jetson IP의 50051로 붙었는지, 8장 등록이 됐는지 확인한다. |
| 추론 결과가 없음 | 사람 프레임 60개가 필요하다. 7.1절대로 엣지가 `--fps 30`인지, 사람이 보이는지 확인한다. |

## 13. 실행 순서 요약

1. Jetson 버전, IP, `python3.10`을 확인한다.
2. Docker를 켜고 계정을 `docker` 그룹에 넣은 뒤 다시 로그인한다.
3. 저장소를 `~/ai_server`로 받는다.
4. `.env`를 만들고 비밀번호와 `0.0.0.0` 수신 주소를 넣는다.
5. `docker compose up -d`로 DB만 켠다.
6. `python3.10` 가상환경을 만들고 TensorRT import를 확인한다.
7. 그 Jetson에서 `trtexec`로 엔진을 만들고 `[I] PASSED`를 확인한다.
8. `cd ~` 후 `python -m ai_server.main`으로 서버를 켠다.
9. `/health`를 확인하고, 엣지는 7.1절대로 30fps에 맞춘다.
10. 파이에서 `device_id`와 공개키를 확인한 뒤, 8장 순서대로 Jetson DB에 등록한다.
11. 엣지를 `<Jetson IP>:50051`, `--fps 30`으로 연결한다.
12. 서버 로그에서 `received batch`와 `p_fall`, `latency_ms`를 확인한다.
