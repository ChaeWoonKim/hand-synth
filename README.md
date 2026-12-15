# HAND SYNTH

웹캠으로 양손의 손가락을 인식해 신스 사운드로 화음을 연주하는 파이썬 프로그램입니다.

## 기능
- 양손 인식: MediaPipe로 손 관절 21개를 찾아 화면에 뼈대를 그립니다.
- 연주: 손가락을 접으면 그 손가락에 연결된 음이 울리고, 펴면 소리가 사라집니다.
  - 왼손: 베이스(낮은 음), 오른손: 코드(높은 음). 같은 번호의 손가락을 함께 접으면 화음이 됩니다.
- 악기 전환: 손을 옆으로 넘기면(스와이프) 악기가 바뀝니다.
- 화면: 감시 카메라 모니터 느낌의 HUD (CAM 01, 시각, REC)

## 만든 동기
(직접 작성)

## 파일 구성
| 파일 | 역할 |
|---|---|
| hand_synth.py | 메인: 웹캠, 손 인식, 손가락·스와이프 판정, 화면 표시 |
| synth_engine.py | 소리 모듈: 신스 소리 생성 및 출력 (hand_synth.py에서 import) |
| requirements.txt | 필요한 라이브러리 목록 |

## 실행 방법
1. 라이브러리 설치
   ```
   pip install -r requirements.txt
   ```
2. 손 인식 모델 파일 `hand_landmarker.task`를 받아 hand_synth.py와 같은 폴더에 넣습니다.
   (MediaPipe Hand Landmarker 공식 페이지에서 받을 수 있습니다)
3. 실행
   ```
   python hand_synth.py
   ```

## 조작법
| 동작 | 결과 |
|---|---|
| 손가락 접기 | 해당 음 연주 |
| 손가락 펴기 | 소리 멈춤 |
| 손을 옆으로 넘기기 | 악기 변경 |
| q | 종료 |

## 직접 수정한 부분
(직접 작성)

## 실행 화면
(캡처 이미지 추가)

## 개발 환경
Python 3.15.2, IDLE, Windows PowerShell, Claude Code
