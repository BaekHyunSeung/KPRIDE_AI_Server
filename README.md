# 낙상 감지 AI 서버

`rev01/proto/fall_inference.proto`와 동일한 스키마로 **엣지 장치를 인증하고 수신한 스켈레톤 배치의 형식을 검증**한다. FastAPI는 HTTP 헬스체크를 제공한다. DB나 배치 저장은 연결하지 않았다.

## 실행

Python 3.10 이상. `Project` 폴더에서 실행한다.

```shell
python -m pip install -r ai_server/requirements.txt
python -m ai_server.main
```

- HTTP: `http://127.0.0.1:8000/health` → `{"status":"ok"}`
- gRPC: `127.0.0.1:50051` → `skeleton.telemetry.SkeletonTelemetryService`

`.env`가 없으면 `ai_server/.env.example`을 `ai_server/.env`로 복사한다. 상대 경로 설정은 `ai_server` 폴더 기준이며, 실행 환경에 이미 지정된 변수는 `.env`보다 우선한다.

## 엣지 장치 등록

1. 엣지에서 사용할 `device_id`와 Ed25519 키 쌍을 준비한다. `device_id`는 하이픈이 포함된 소문자 UUID 문자열이다.
2. 서버의 `ai_server/data/device_keys.json`에 장치 UUID와 공개키를 등록한다. 공개키 값은 PEM이 아닌 **32바이트 원시 공개키를 Base64로 인코딩한 값**이다. 개인키는 엣지에만 둔다.

```json
{
  "018f0000-0000-7000-8000-000000000001": "<32바이트 공개키의 Base64>"
}
```

3. `ai_server/.env`에 `GRPC_DEVICE_KEYS_FILE=data/device_keys.json`을 지정하고 서버를 재시작한다. 이 설정이 비어 있으면 서버는 실행되지만 등록 장치가 없으므로 모든 `Handshake`를 거절한다.

기본 gRPC 주소는 로컬 테스트용이며 TLS는 구성하지 않았다.

## gRPC 연결 흐름

1. **`Handshake`** — `device_id`, epoch 밀리초 `timestamp_ms`, 일회용 16~32자리 16진수 `nonce`, Ed25519 서명을 보낸다. 서명 대상은 ASCII 문자열 `SKELETON-CONNECT-V1|<device_id>|<timestamp_ms>|<nonce>`다. 서버는 공개키로 서명을 확인하고, ±60초 시각 범위와 nonce 재사용 여부를 검증한 뒤 UUIDv7 `session_id`를 발급한다. 세션과 nonce는 메모리에만 유지되므로 서버 재시작 후에는 다시 인증해야 한다.
2. **`StreamKeypointBatches`** — 장치와 `session_id`의 일치 여부, 배치·프레임 시각과 순서, 관절 ID·좌표·신뢰도 범위를 확인한다. 엣지의 정상 전송 단위는 15프레임(0.5초)이며, 서버는 빈 배치를 거절한다. 선택 필드인 `payload_signature`는 길이만 검증한다. Ed25519 서명 검증은 장치 인증용 `Handshake`에서 수행한다.
3. **`BatchAck`** — `rev01` 계약의 `success=true`는 저장 완료를 뜻하므로, 현재 서버는 이를 반환하지 않는다. 형식 검증을 통과한 배치는 `success=false`, `error="batch validated; not persisted"`로 응답한다. 형식이나 세션이 잘못된 배치는 해당 검증 오류를 돌려준다.

## Proto 재생성 및 테스트

스키마를 변경했을 때만 Python 스텁을 다시 생성한다. `Project` 폴더에서 다음을 실행한다.

```shell
python -m pip install grpcio-tools==1.82.1
python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. ai_server/proto/fall_inference.proto
```

실제 gRPC 연결을 여는 테스트는 테스트용 키 쌍을 메모리에서 생성한다. `.env`에 테스트용 키를 등록할 필요는 없다.

```shell
python -m unittest discover -s tests -v
```
