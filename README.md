# 낙상 감지 AI 서버

엣지 기기를 인증하고 gRPC로 스켈레톤 배치를 받아 기기별 프레임 큐에 저장한다. 채널 변환과 모델 추론은 아직 구현하지 않았다.

## 구성

| 파일 | 역할 |
| --- | --- |
| `main.py` | 설정 로드, 서버 시작·종료, 유휴 세션 정리, `/health` |
| `grpc_server.py` | Handshake, 배치 검증, 서명 확인, ACK 응답 |
| `frame_queue.py` | 좌표 복원, 누락 처리, 기기별 프레임 큐 |
| `db.py` | PostgreSQL 기기 조회와 세션 관리 |
| `schema.sql` | `devices`, `sessions` 테이블 정의 |
| `proto/` | gRPC 메시지 정의와 생성된 Python 코드 |

## DB 준비

기기와 세션은 PostgreSQL에 저장한다. 서버를 실행하기 전에 계정과 DB를 만든다.

```shell
sudo apt install postgresql
sudo -u postgres createuser --pwprompt kpride
sudo -u postgres createdb --owner kpride kpride
```

테이블은 서버가 시작할 때 `schema.sql`로 자동 생성한다. 서버가 시작하고 종료할 때 모든 활성 세션을 닫으므로, DB 하나에는 서버 하나만 연결한다.

## 설정

`.env`가 없으면 `ai_server/.env.example`을 `ai_server/.env`로 복사하고 `DATABASE_URL`을 채운다. 실행 환경에 이미 지정된 변수는 `.env`보다 우선한다.

```ini
DATABASE_URL=postgresql://kpride:<비밀번호>@127.0.0.1:5432/kpride
```

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `APP_HOST` | `127.0.0.1` | HTTP 주소 |
| `APP_PORT` | `8000` | HTTP 포트 |
| `GRPC_HOST` | `127.0.0.1` | gRPC 주소. 다른 기기에서 접속하려면 `0.0.0.0` 등으로 지정 |
| `GRPC_PORT` | `50051` | gRPC 포트 |
| `DATABASE_URL` | 없음 (필수) | PostgreSQL 접속 주소 |
| `SESSION_IDLE_TIMEOUT_SEC` | `300` | 세션 유휴 제한 시간(초). 1~86400 |
| `FRAME_QUEUE_SIZE` | `120` | 기기당 최대 프레임 수. 60~100000 |
| `MAX_INTERPOLATED_FRAMES` | `5` | 보간할 최대 연속 누락 프레임 수. 1~60 |

## 실행

Python 3.10 이상이 필요하다. 코드가 `ai_server` 패키지를 참조하므로 저장소 폴더 이름은 `ai_server`여야 하고, 그 상위 폴더에서 실행한다.

```shell
python -m pip install -r ai_server/requirements.txt
python -m ai_server.main
```

- HTTP: `http://127.0.0.1:8000/health` → `{"status":"ok"}`
- gRPC: `127.0.0.1:50051` → `skeleton.telemetry.SkeletonTelemetryService`

gRPC에 TLS는 구성하지 않았다.

## 엣지 기기 등록

`bhoaneyes_keygen`이 만든 `device_id`와 16진수 공개키를 `devices` 테이블에 넣는다. 개인키는 엣지에만 둔다. 변경 사항은 서버 재시작 없이 반영된다.

```sql
-- 등록
INSERT INTO devices (device_id, public_key, name)
VALUES ('<device_id>', decode('<64자리 16진수 공개키>', 'hex'), 'living-room');

-- 비활성화 (활성 세션도 함께 종료)
UPDATE devices SET is_active = false WHERE device_id = '<device_id>';
```

## gRPC 연결 흐름

1. **`Handshake`** — `device_id`, epoch 밀리초 `timestamp_ms`, 일회용 16~32자리 16진수 `nonce`, Ed25519 서명을 보낸다. 서명 대상은 ASCII 문자열 `SKELETON-CONNECT-V1|<device_id>|<timestamp_ms>|<nonce>`다. 서버는 공개키로 서명을 확인하고, ±60초 시각 범위와 nonce 재사용 여부를 검증한 뒤 UUIDv7 `session_id`를 발급한다. 세션과 nonce는 `sessions` 테이블에 저장한다.
2. **`StreamKeypointBatches`** — 배치마다 아래 순서로 처리한다.
   - ID 형식, `batch_seq`, 배치·프레임 시각과 순서, 좌표 변환 크기, 관절 ID(0~16)·좌표·신뢰도 범위를 확인한다. 빈 배치는 거절한다.
   - `session_id`가 해당 기기의 활성 세션인지 확인한다.
   - 필수 필드인 `payload_signature`를 기기 공개키로 검증한다. 서명 대상은 엣지 `canonical.cpp`와 같은 `SKELETON-BATCH-V1` 정규화 바이트(`batch_signing_bytes`)다.
   - 세션 정보를 갱신하고 프레임 큐에 저장한다.
3. **`BatchAck`** — 배치를 정상 수신하면 `success=true`(`error`는 빈 값)로 응답한다. 형식, 세션, 서명이 잘못된 배치는 `success=false`와 해당 오류를 돌려준다. DB 오류가 나면 `server temporarily unavailable`을 돌려준다.

## 프레임 큐

큐는 기기마다 메모리에 하나씩 만들어지며, 서버를 종료하면 사라진다.

- **저장:** 배치를 받으면 좌표에 `target_width`·`target_height`를 곱해 픽셀 좌표로 복원한다. 프레임마다 `capture_ts_ns`와 관절 17개의 `(x, y, confidence)`를 저장한다. 받지 못한 관절은 `(0, 0, 0)`이고, 사람이 없는 프레임은 관절 목록이 비어 있다.
- **보간:** 연속으로 빠진 프레임이 `MAX_INTERPOLATED_FRAMES` 이하면 앞뒤 프레임으로 선형 보간한다. 보간할 관절이 없으면 사람이 없는 프레임으로 채운다.
- **초기화:** 배치가 빠졌거나, 프레임이 한도보다 많이 빠졌거나, `frame_seq`가 역행했거나, 세션이 바뀌면 그 기기의 큐를 비우고 다시 모은다.
- **중복:** `batch_seq`가 마지막 값 이하인 배치는 무시한다.
- **용량:** 기본 120프레임은 30fps 기준 4초 분량이다. 넘치면 가장 오래된 프레임부터 버린다.
- **조회:** `next_window(device_id)`는 가장 오래된 60프레임을 돌려주고 15프레임씩 이동한다. 60프레임이 모이지 않았으면 `None`을 돌려준다. 아직 이 함수를 호출하는 코드는 없다.

큐 내부 처리는 `BatchAck`에 영향을 주지 않는다. 배치 누락, 긴 프레임 누락, 순번 역행, 중복 배치는 경고 로그로 남는다.

## 세션 관리

기기당 활성 세션은 하나다. `id`는 DB 내부용 자동 증가 번호이고, `session_id`는 엣지와 주고받는 UUIDv7이다. 정상 배치를 받을 때마다 `last_seen_at`을 갱신하고, `last_batch_seq`에는 받은 값 중 가장 큰 `batch_seq`를 기록한다. 세션이 종료되면 `closed_at`과 아래 `close_reason`을 기록한다.

- `replaced`: 같은 기기가 다시 Handshake함
- `idle_timeout`: `SESSION_IDLE_TIMEOUT_SEC` 동안 정상 배치가 없음. 서버가 최대 10초 간격으로 확인한다.
- `server_shutdown`: 서버가 종료됨. 비정상 종료로 남은 세션은 다음 시작 때 닫는다.
- `device_disabled`: 기기가 비활성화됨

## Proto 재생성 및 테스트

스키마를 변경했을 때만 Python 스텁을 다시 생성한다. `ai_server`의 상위 폴더에서 실행한다.

```shell
python -m pip install grpcio-tools==1.82.1
python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. ai_server/proto/fall_inference.proto
```

테스트는 `ai_server`와 같은 위치의 `tests` 폴더에 있다. gRPC 테스트에는 PostgreSQL이 필요하며 테스트마다 임시 스키마를 만들고 지운다. `TEST_DATABASE_URL`이 없으면 gRPC 테스트를 건너뛰고 프레임 큐와 서명 형식 테스트만 실행한다.

```shell
TEST_DATABASE_URL=postgresql://kpride:<비밀번호>@127.0.0.1:5432/kpride_test python -m unittest discover -s tests -v
```
