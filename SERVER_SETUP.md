# AI 서버 실행 가이드

Jetson에서 낙상 감지 AI 서버를 처음부터 실행하는 방법을 순서대로 정리한 문서다. DB만 Docker로 켜고, 서버는 Jetson에서 직접 실행한다. 모델 입출력을 확인한 뒤에 서버 전체를 Docker로 올린다.

## 0. 준비물

| 항목 | 설명 |
| --- | --- |
| Jetson | JetPack 6.x가 설치된 Orin 계열. 서버와 DB, 추론이 모두 여기서 실행된다. |
| 네트워크 | Jetson과 엣지(라즈베리파이)가 서로 접속할 수 있어야 한다. |
| 엣지 기기 정보 | 엣지에서 `bhoaneyes_keygen`으로 만든 `device_id`와 공개키(16진수 64자리) |
| 저장소 | `https://github.com/BaekHyunSeung/KPRIDE_AI_Server` |

서버 코드는 `ai_server`라는 이름의 패키지를 불러오므로, **서버 파일을 담은 최상위 폴더 이름이 반드시 `ai_server`여야 한다.** 아래 명령은 모두 Jetson 터미널에서 실행한다. Docker 명령은 일반 계정으로 실행한다.

## 1. Jetson 상태 확인

```shell
# JetPack(L4T) 버전 확인. R36으로 시작하면 JetPack 6이다.
cat /etc/nv_tegra_release

# 디스크 여유 공간 확인
df -h ~

# Jetson의 IP 주소 확인. 엣지 설정에 사용한다.
hostname -I
```

## 2. Docker 준비

DB 컨테이너만 Docker로 실행한다.

### 2.1 설치 확인

JetPack에는 Docker가 기본으로 들어 있다.

```shell
docker --version
docker compose version
```

두 명령 모두 버전이 출력되면 2.2로 넘어간다. `docker: command not found`가 나오면 Docker를 설치한다.

```shell
sudo apt update
sudo apt install -y docker.io docker-compose-v2
```

`docker compose version`에서 오류가 나면 Compose 플러그인을 설치한다.

```shell
sudo apt install -y docker-compose-v2
```

### 2.2 Docker 서비스 켜기

```shell
# 지금 바로 켜고, 재부팅 후에도 자동으로 켜지게 한다.
sudo systemctl enable --now docker

# 상태 확인. Active: active (running)이 보이면 정상이다.
sudo systemctl status docker
```

### 2.3 일반 계정으로 Docker 쓰기

현재 계정을 `docker` 그룹에 넣는다. 그룹 추가는 관리자 권한이 필요하므로 이 명령에만 `sudo`를 쓴다.

```shell
sudo usermod -aG docker $USER
```

SSH를 끊고 다시 접속한 뒤 확인한다.

```shell
groups
docker ps
```

`groups`에 `docker`가 있고, `docker ps`가 `sudo` 없이 되면 이후 Docker 명령은 일반 계정으로 실행한다.

## 3. 서버 코드 받기

저장소를 받을 때 폴더 이름을 `ai_server`로 지정한다.

```shell
cd ~
git clone https://github.com/BaekHyunSeung/KPRIDE_AI_Server.git ai_server
cd ai_server
ls
```

이미 다른 이름으로 받았다면 이름을 바꾼다.

```shell
mv KPRIDE_AI_Server ai_server
```

`ls` 결과에 아래 파일과 폴더가 있어야 한다.

```text
docker-compose.yml  requirements.txt
main.py  db.py  schema.sql  models/  proto/  .env.example
```

`models/` 안에 `ctr_gcn_binary.onnx`와 `ctr_gcn_binary.onnx.data`가 있는지 확인한다.

```shell
ls models
```

## 4. 설정 파일 만들기

```shell
cd ~/ai_server
cp .env.example .env
nano .env
```

`POSTGRES_PASSWORD`와 `DATABASE_URL`의 `CHANGE_ME`를 같은 DB 비밀번호로 바꾼다. 비밀번호에는 영문과 숫자만 사용한다. `@`, `:`, `/` 같은 문자는 DB 접속 주소와 섞여 접속에 실패할 수 있다.

다른 기기에서 서버에 접속하려면 아래 값도 확인한다.

```ini
APP_HOST=0.0.0.0
GRPC_HOST=0.0.0.0
POSTGRES_PASSWORD=원하는비밀번호
DATABASE_URL=postgresql://kpride:원하는비밀번호@127.0.0.1:5432/kpride
```

저장은 `Ctrl+O`, `Enter`, 종료는 `Ctrl+X`다. `.env`에는 비밀번호가 들어가므로 Git에 올리지 않는다. `.gitignore`에 이미 제외되어 있다.

## 5. DB 실행

```shell
cd ~/ai_server
docker compose up -d
docker compose ps
```

PostgreSQL 컨테이너가 시작되고 `kpride` 계정과 DB를 만든다. `db`가 `healthy`이면 정상이다. 데이터는 `db-data` 볼륨에 보관한다. DB 포트는 Jetson 안의 `127.0.0.1:5432`에만 열린다.

## 6. 서버 직접 실행

### 6.1 필요한 프로그램 설치

```shell
sudo apt update
sudo apt install -y python3-venv python3-pip python3-libnvinfer
```

### 6.2 가상환경 설정

서버 실행은 반드시 `ai_server` 폴더의 상위 폴더에서 한다. JetPack의 TensorRT를 가상환경에서 쓰려면 `--system-site-packages`를 붙인다.

```shell
cd ~
python3 -m venv --system-site-packages ai_server/.venv
source ai_server/.venv/bin/activate
pip install --upgrade pip
pip install -r ai_server/requirements.txt

# TensorRT를 불러올 수 있는지 확인한다.
python -c "import tensorrt; print(tensorrt.__version__)"
```

터미널을 새로 열 때마다 `source ~/ai_server/.venv/bin/activate`를 다시 실행해야 한다. 가상환경을 나가려면 `deactivate`를 입력한다.

### 6.3 엔진 생성과 모델 입출력 확인

저장소에 들어 있는 엔진은 다른 장비에서 만든 것일 수 있다. 이 Jetson에서 다시 만든다. `trtexec`는 엔진을 만든 뒤 입력·출력 텐서와 추론이 되는지도 출력한다.

```shell
cd ~/ai_server
/usr/src/tensorrt/bin/trtexec --onnx=models/ctr_gcn_binary.onnx --saveEngine=models/ctr_gcn_binary_fp16.engine --fp16
```

입력은 `input`, 출력은 `logits`여야 한다. 마지막에 오류 없이 끝나면 이 Jetson에서 모델 입출력이 동작하는 것이다.

### 6.4 서버 실행

```shell
cd ~
source ai_server/.venv/bin/activate
python -m ai_server.main
```

서버는 이 터미널에서 계속 실행된다. 종료하려면 `Ctrl+C`를 누른다. 시작할 때 엔진을 읽고, 읽기에 실패하면 종료한다.

## 7. 실행 확인

다른 터미널에서 확인한다.

```shell
curl http://127.0.0.1:8000/health
```

`{"status":"ok"}`가 나오면 서버가 켜진 것이다. 서버 터미널에 아래가 보이면 DB 연결과 모델 로드가 끝난 것이다.

```text
AI server started (gRPC 0.0.0.0:50051, 0 registered devices)
```

`0 registered devices`는 아직 등록된 엣지 기기가 없다는 뜻이며, 8장에서 등록한다.

## 8. 엣지 기기 등록

서버는 DB에 등록된 기기만 받는다. 엣지에서 만든 `device_id`와 공개키를 등록한다.

```shell
cd ~/ai_server
docker compose exec db psql -U kpride -d kpride
```

`psql` 화면에서 아래 SQL을 실행한다. `<...>` 부분은 실제 값으로 바꾼다.

```sql
INSERT INTO devices (device_id, public_key, name)
VALUES ('<device_id>', decode('<공개키 16진수 64자리>', 'hex'), 'living-room');
```

등록된 기기를 확인한다.

```sql
SELECT device_id, name, is_active FROM devices;
```

`psql`은 `\q`로 나간다. 등록은 서버를 재시작하지 않아도 바로 적용된다.

기기를 잠시 막으려면 아래처럼 비활성화한다. 해당 기기의 접속 중인 세션도 함께 종료된다.

```sql
UPDATE devices SET is_active = false WHERE device_id = '<device_id>';
```

## 9. 엣지 연결

엣지 설정에서 서버 주소를 Jetson IP와 gRPC 포트로 지정한다.

```text
<Jetson IP>:50051
```

서버는 30fps, 60프레임(2초) 단위로 판단하므로 엣지는 30fps로 실행한다. 현재 엣지 코드의 기본값은 60fps이므로 `--fps 30`을 지정한다.

엣지가 연결되면 서버 로그에 추론 결과가 0.5초마다 출력된다.

```text
device=<device_id> ts=<촬영 시각> p_fall=0.123 streak=0/3
```

- `p_fall`: 낙상 확률. 0에 가까우면 정상, 1에 가까우면 낙상이다.
- `streak`: 낙상 확률이 0.6 이상으로 연속해서 나온 횟수다.
- 3번 연속이면 `fall detected`가 출력된다.

사람이 화면에 들어온 뒤 약 2초가 지나야 첫 결과가 나온다.

## 10. 운영 명령

```shell
cd ~/ai_server

# DB 상태
docker compose ps

# DB만 재시작
docker compose restart db

# DB 중지. 데이터와 등록한 기기는 유지된다.
docker compose down

# DB 다시 시작
docker compose up -d

# DB 중지하고 데이터까지 삭제. 등록한 기기도 사라진다.
docker compose down -v
```

서버는 `python -m ai_server.main`을 실행한 터미널에서 로그를 보고, `Ctrl+C`로 중지한다.

`restart: unless-stopped`로 설정되어 있어, Jetson을 재부팅하면 DB가 자동으로 다시 켜진다. 서버는 다시 직접 실행해야 한다. `docker compose down`으로 DB를 직접 중지한 경우에는 DB도 자동으로 켜지지 않는다.

DB를 직접 열어 보려면 아래 명령을 쓴다.

```shell
docker compose exec db psql -U kpride -d kpride
```

## 11. 문제 해결

| 증상 | 원인과 해결 |
| --- | --- |
| `set POSTGRES_PASSWORD in .env` | `.env`가 없거나 `POSTGRES_PASSWORD`가 비어 있다. 4장을 다시 진행한다. |
| `docker: command not found` | Docker가 설치되지 않았다. 2.1절을 진행한다. |
| `Cannot connect to the Docker daemon` | Docker 서비스가 꺼져 있다. `sudo systemctl start docker`를 실행한다. |
| `permission denied` while connecting to Docker | 계정이 `docker` 그룹에 없거나, 그룹 추가 후 다시 로그인하지 않았다. 2.3절을 진행한다. |
| `No module named 'ai_server'` | 폴더 이름이 `ai_server`가 아니거나, 상위 폴더가 아닌 곳에서 실행했다. `cd ~` 후 `python -m ai_server.main`으로 실행한다. |
| `No module named 'tensorrt'` | 가상환경을 `--system-site-packages` 없이 만들었다. 6.2절처럼 다시 만든다. |
| 서버 로그에 `password authentication failed` | `.env`의 `POSTGRES_PASSWORD`와 `DATABASE_URL` 비밀번호가 다르거나, DB를 처음 만든 뒤에 비밀번호를 바꿨다. 기존 비밀번호로 되돌리거나, 등록 정보를 백업한 뒤 `docker compose down -v`로 DB를 지우고 다시 시작한다. |
| `DATABASE_URL is not set` | `.env`에 `DATABASE_URL`이 없다. 4장을 다시 진행한다. |
| 엔진 생성 실패 | `models/ctr_gcn_binary.onnx`와 `.onnx.data`가 같은 폴더에 있는지 확인한다. |
| `cannot load ... engine` | 엔진이 없거나 다른 장비에서 만든 엔진이다. 6.3절처럼 이 Jetson에서 다시 만든다. |
| 엣지 Handshake 실패 `unknown device` | 기기가 등록되지 않았거나 비활성화되었다. 8장을 확인한다. |
| 엣지가 서버에 접속하지 못함 | `.env`의 `GRPC_HOST`가 `0.0.0.0`인지, Jetson IP와 포트 50051, 두 기기가 같은 네트워크에 있는지 확인한다. |
| 추론 결과가 나오지 않음 | 사람이 검출된 프레임이 60개 모여야 한다. 엣지가 30fps로 실행 중인지, 사람이 화면에 보이는지 확인한다. |
| 추론 결과가 너무 자주 나오거나 구간이 짧음 | 엣지가 60fps로 실행 중이다. `--fps 30`으로 실행한다. |

## 12. 실행 순서 요약

1. `cat /etc/nv_tegra_release`로 Jetson 버전을 확인한다.
2. `sudo systemctl enable --now docker`로 Docker를 켠다.
3. 계정을 `docker` 그룹에 넣고 다시 로그인한다.
4. 저장소를 `ai_server` 폴더 이름으로 받는다.
5. `.env`를 만들고 `POSTGRES_PASSWORD`와 `DATABASE_URL`을 입력한다.
6. `docker compose up -d`로 DB만 켠다.
7. 가상환경을 만들고 이 Jetson에서 TensorRT 엔진을 만든다.
8. `python -m ai_server.main`으로 서버를 직접 실행한다.
9. `curl http://127.0.0.1:8000/health`로 확인한다.
10. 엣지 기기를 DB에 등록한다.
11. 엣지를 Jetson IP의 50051 포트로, `--fps 30`으로 실행한다.
12. 서버 터미널에서 추론 결과를 확인한다.
13. 모델 입출력이 확인되면 서버 전체를 Docker로 올리는 작업을 진행한다.
