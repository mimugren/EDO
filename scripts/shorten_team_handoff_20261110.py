from pathlib import Path

root=Path(__file__).resolve().parents[1]
source=(root/'scripts/build_team_handoff_20261110.py').read_text(encoding='utf-8')
start=source.index('    # 1. A defensible')
end=source.index('    doc.core_properties.title',start)
replacement='''    doc.add_heading('생성 모델과 CFD 연결',0)
    p('팀원 작업 기준과 현재 예비 결과',style='Subtitle')
    h('모델이 해야 할 변환')
    p('실수 벡터 z → Decoder 또는 생성기 → 단일 채널 높이맵',bold=True)
    p('AE를 사용하면 높이맵 → Encoder → z → Decoder → 높이맵으로 학습한다. 학습 후에는 z를 입력해 형상을 만드는 Decoder가 필요하다.')
    table(['항목','전달 규격'],[
        ['잠재 표현 z','샘플 하나는 실수 128개의 벡터 (128,). 배치는 (N, 128). 각 성분을 높이·각도 등의 물리량으로 미리 지정하지 않는다.'],
        ['출력 높이맵','샘플 하나는 (1, 256, 256), 배치는 (N, 1, 256, 256). float32, 값의 범위는 0~1.'],
        ['물리적 형상','평면 20×20 mm. 픽셀 값 H의 높이는 10H mm. 각 위치는 바닥부터 해당 높이까지 고체로 채운다.'],
        ['좌표와 후처리','행=y, 열=x이며 공기는 +x로 흐른다. H<0.05는 0, 나머지는 유지한다. CFD에서는 높이를 0.5 mm 간격으로 반올림한다.'],
        ['모델 전달물','z와 대응 높이맵, 고정된 모델 체크포인트, decode(z) 실행 코드. 같은 z에서 같은 형상이 재현되어야 한다.']
    ],[1.35,5.71])
    h('z는 어떤 모양인가')
    p('예: z = [0.12, -0.73, 0.04, …, 1.08] — 총 128개의 실수',bold=True)
    p('z 자체는 이미지나 3D 배열이 아니다. 형상을 압축해 표현한 좌표이다. 높이맵은 0~1이지만 z의 범위는 모델에 따라 정하며, 현재처럼 반드시 0~1로 제한할 필요는 없다.')
    p('우선 현재 예측 근거가 있는 128차원으로 연결한다. 32·64차원은 비교 후보이며, 적정 차원은 아직 확정하지 않았다. 출력 해상도와 z 차원은 별개이다.')
    h('CFD와 최적화 연결')
    p('z → 형상 → CFD → 최고온도와 압력차\\nGP는 z에서 성능을 예측하고, BO는 다음 CFD에 보낼 z를 선택한다.',bold=True)
    p('직선·곡선·분기·핀 배열과 높이 변화를 표현할 수 있다. 바닥판은 CFD에서 추가한다. 아래가 빈 다리나 내부 수평 터널은 현재 높이맵으로 표현하지 않는다.')

    page('연구 차별성과 현재 근거')
    h('교수님 질문에 대한 답변')
    p('우리는 다양한 방열판 형상을 학습한 잠재 표현 z를 설계변수로 사용한다. 이 공간에서 GP로 열·유동 성능과 불확실성을 예측하고, BO로 다음 형상을 선택해 제한된 CFD 계산으로 좋은 설계를 찾는 것이 목표이다.')
    p('HeatGen은 두 핀의 Bézier 제어점 48개를 사용한다. 우리는 핀의 윤곽뿐 아니라 배치·연결·높이 변화까지 표현하는 학습 공간을 탐색한다. 차별성은 이 형상 범위와 CFD 탐색 효율로 입증한다. 잠재 공간 BO 자체에는 선행 연구가 있다 [1, 2].')
    h('48개 계산으로 확인한 것')
    p('6개 형상 그룹에서 각 8개, 총 48개를 1,000회씩 계산했다. 안정화 기준 미달 6개를 제외한 42개로 GP를 평가했다. 입력은 현재 64×64 높이맵에 대응하는 128차원 z이다.')
    p('6-fold가 아니라 LOO 교차검증이다. 41개로 학습하고 남은 1개를 예측하는 과정을 42번 반복했다.',bold=True)
    table(['전체 42개 LOO','최고온도','압력차'],[
        ['예측 오차 RMSE','3.857°C','0.198 Pa'],
        ['결정계수 R²','0.750','0.799'],
        ['순위상관','0.881','0.916'],
        ['95% 예측구간 포함률','97.6%','95.2%']
    ],[3.1,1.98,1.98])
    p('같은 신규 32개를 비교하면, 기존 10개 GP 대비 확장 GP의 RMSE는 온도 8.073→3.834°C, 압력차 0.384→0.182 Pa로 줄었다. 예측 NLL도 각각 3.468→2.546, 0.406→−0.547로 개선됐다.')
    p('현재 형상 분포에서는 z로 성능을 예측할 수 있다는 예비 근거를 얻었다. 새 형상 그룹의 일반화와 실제 BO 개선 효과는 다음 검증 대상이다.',bold=True)
    h('비교 결과는 계산 완료 후 추가')
    p('HeatGen 원본 초기 핀, 직선 판핀, 원형·타원형 핀 배열과 우리 DOE 형상을 동일 조건에서 비교한다. 최고온도·압력차와 재료량을 함께 정리한다.')
    h('근거')
    link('[1] HeatGen — 두 Bézier 핀을 이용한 생성 설계','https://arxiv.org/html/2511.09578v1')
    link('[2] Nakano and Sasaki — VAE 잠재 공간과 BO를 결합한 설계','https://www.compumag.org/Proceedings/2025_Naples/Compumag2025/USB_up/WP2A-10-353.pdf')
    p('내부 수치: doe48_1000_20261110/doe_analysis.json 및 uncertainty_audit/metrics.json. 기준: 2026년 11월 10일.',style='Caption')
'''
target=root/'scripts/build_team_handoff_short_20261110.py'
target.write_text(source[:start]+replacement+source[end:],encoding='utf-8')
exec(compile(target.read_text(encoding='utf-8'),str(target),'exec'),{'__name__':'__main__','__file__':str(target)})
