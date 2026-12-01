# Step 9: Atomic & Clone-Ready MDMP Cycle (`doc/09_atomicReadinessMdmp.md`)

## 1. Commander's Intent
GitHub에서 누구나 `git clone`한 직후 개인 쉘 환경(`pi` CLI, `myos/env-helpers.sh`, 수동 `PYTHONPATH=src`) 없이 **즉시 설치·테스트·벤치마크 실행이 가능한 Atomic 상태**로 전환합니다. Python 공개 함수 시그니처, 8-Key Sanitizer 스키마, Hard Clamping 경계, CSV 출력 포맷 및 기존 단위 테스트 계약은 그대로 보존하며, `OpenAiCompatibleBackend`의 LLM 프롬프트 페이로드는 `PiCliBackend`와 동일하게 `_buildCalibratorPrompt()` 기반 그룹 집계 요약(레코드 단위 `timestamp_s`/`confidence_p` 제외)으로 통일합니다.

---

## 2. COA Comparison (`mdmp-redteam` Semicolon Format)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `COA 1 (Docs + Scripts Only)`;`pyproject.toml` 스크립트 + `.env.example` + README 셋업만 추가;최소 변경;`OpenAiCompatibleBackend` 구형 프롬프트·크래시 위험 잔존 및 `--live-http` 미지원;매우 낮음;외부 사용자 Ollama/OpenAI 실행 시 크래시
- `COA 2 (Atomic Packaging + Unified Backends + Bilingual Setup — Adopted)`;`[project.scripts]` + `OpenAiCompatibleBackend` 경화(`_buildCalibratorPrompt`, `parseSuccesses`, 안전 폴백) + `--live-http` + `.env.example` + README/README.ko.md 셋업 가이드;외부 의존성 0개 추가(`numpy>=2.0` 유지), 오프라인/HTTP/Ollama/Pi 동일 계약 실행;4개 파일 소폭 수정 + 테스트 추가;낮음;PEP 668 환경에서 venv 없이 전역 pip 시도 시 사용자 혼선
- `COA 3 (Docker + Makefile)`;Docker 이미지화;OS 완전 격리;Zero-bloat 순수 Python+NumPy 철학에 역행;높음;불필요한 유지보수 비용

---

## 3. Red-Team Findings & Mitigations
`finding;severity;attackOrFailureVector;mitigation;status`

- `RT-A1 (PEP 668 Pip Failure)`;`Medium`;Debian/Ubuntu/macOS에서 전역 `pip install -e .`가 externally-managed-environment로 실패;README/README.ko.md에 `python3 -m venv .venv` 및 `uv sync`를 표준 셋업으로 명시;`Mitigated`
- `RT-A2 (HTTP Backend Uncaught Exception)`;`High`;`OpenAiCompatibleBackend`가 `URLError`/`TimeoutError` 시 예외를 던져 `noop` 폴백을 무력화;예외 처리로 `""` 반환(`noop` 폴백) + `testOpenAiCompatibleBackendFallsBackSafelyOnNetworkError` 단위 테스트 추가;`Mitigated`
- `RT-A3 (Secret Hygiene)`;`Critical`;`.env.example` 외 실제 `.env`가 실수로 커밋될 위험;`.gitignore`의 `.env*` + `!.env.example` 규칙 유지 및 `.env.example`에는 Ollama 기본 더미값만 수록;`Mitigated`

---

## 4. Verdict
- **Verdict: `GO`** (기존 In/Out 불변 및 13개 단위 테스트 + `venv` CLI 설치 검증 통과 기준)
