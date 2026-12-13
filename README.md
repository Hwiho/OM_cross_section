# OM Cross-Section Analyzer (v2.1 MVP)

초음파 커터로 절단한 **전고체 바이셀(7층 단독 바이셀 주력 + 다층 적층 셀·고배율 부분 단면 확장 지원)** 광학현미경(OM) 단면 이미지의 반자동 층 경계 측정·양극 식각 정량화·배치별 통계 리포팅 데스크톱 애플리케이션입니다.

- 설계 문서: [설계_계획서.md](./설계_계획서.md)
- Phase 0 실증 보고서: [phase0_진단_보고서.md](./phase0_진단_보고서.md)
- 쟁점 검증 추적표: [attorney.md](./attorney.md)

## 실행 방법

### 1. GUI 실행
```bash
python main.py
```
- **탭 1 (단면 측정 & 스플라인 검수)**: 폴더/이미지 로드, 자동 초벌 경계선 탐색(`CIELAB + local_std + DP`), 스플라인 제어점 드래그 보정, 결함 제외 ROI·박리/공극·변질부(선택) 폴리곤, 수동 2점 스케일 보정, 다층 셀용 `+ 경계선 / - 경계선` 편집.
- **탭 2 (배치 집계 & 검증·Excel 출력)**: 유효 측정 폭 가중 평균 ± 셀 내 위치 간 표준편차 집계, 참고용 절단각 역산기(`C4`), 기존 수작업 측정값 Bland-Altman 대조 검증(`N19`), 3시트(+다층셀 시트) Excel·CSV·오버레이 PNG 일괄 내보내기.

### 2. CLI 배치 실행 (헤드리스 일괄 분석)
```bash
python main.py --batch-input /path/to/OM_data --output-dir ./outputs
```

### 3. 테스트 실행
```bash
pytest tests -v
```
