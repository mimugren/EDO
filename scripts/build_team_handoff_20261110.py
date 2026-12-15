"""Build the editable Korean team handoff from verified project artifacts."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/team_handoff_20261110'
BATCH=ROOT/'outputs/doe48_1000_20261110'
FONT='맑은 고딕'

def main():
    OUT.mkdir(exist_ok=True)
    analysis=json.loads((BATCH/'doe_analysis.json').read_text())
    uncertainty=json.loads((BATCH/'uncertainty_audit/metrics.json').read_text())
    manifest=json.loads((BATCH/'manifest.json').read_text())
    baseline=json.loads((ROOT/'outputs/heatgen_baselines_256_20261110/manifest.json').read_text())
    assert analysis['n_eligible']==42 and len(analysis['matched_new_pair_indices'])==32
    doc=Document();sec=doc.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=Inches(.66);sec.bottom_margin=Inches(.62);sec.left_margin=Inches(.72);sec.right_margin=Inches(.72)
    sec.header_distance=Inches(.26);sec.footer_distance=Inches(.25)
    for grid in list(sec._sectPr.findall(qn('w:docGrid'))):sec._sectPr.remove(grid)
    for style in doc.styles:
        for border in list(style._element.iter(qn('w:pBdr'))):border.getparent().remove(border)
        pp=style._element.get_or_add_pPr()
        snap=OxmlElement('w:snapToGrid');snap.set(qn('w:val'),'0');pp.append(snap)
    for name,size in [('Normal',11),('Title',23),('Subtitle',11),('Heading 1',17),('Heading 2',12.5),('Caption',9)]:
        s=doc.styles[name];s.font.name=FONT;s.font.size=Pt(size);s.font.color.rgb=RGBColor(0,0,0)
        s._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),FONT)
        s.paragraph_format.space_after=Pt(7);s.paragraph_format.line_spacing=Pt(size*1.5)
        if name.startswith('Heading'):s.paragraph_format.space_before=Pt(10)
    doc.styles['Normal'].paragraph_format.widow_control=True
    doc.styles['Subtitle'].font.italic=False
    header=sec.header.paragraphs[0];header.text='EDO 팀 공유 자료   |   2026년 11월 10일';header.runs[0].font.size=Pt(9)
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    foot.add_run('EDO  ·  ')
    f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');foot._p.append(f)
    for r in foot.runs:r.font.size=Pt(9)
    def p(text='',bold=False,style=None):
        q=doc.add_paragraph(style=style);r=q.add_run(text);r.bold=bold;return q
    def h(text):doc.add_heading(text,level=2)
    def page(title):
        q=doc.add_heading(title,level=1);q.paragraph_format.page_break_before=True
    def link(label,url):
        q=doc.add_paragraph();hyper=OxmlElement('w:hyperlink');hyper.set(qn('r:id'),q.part.relate_to(url,RELATIONSHIP_TYPE.HYPERLINK,is_external=True))
        r=OxmlElement('w:r');rp=OxmlElement('w:rPr');font=OxmlElement('w:rFonts');font.set(qn('w:eastAsia'),FONT);rp.append(font)
        color=OxmlElement('w:color');color.set(qn('w:val'),'245E7A');rp.append(color);r.append(rp);t=OxmlElement('w:t');t.text=label;r.append(t);hyper.append(r);q._p.append(hyper)
        return q
    def table(headers,rows,widths):
        t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        for c,w in zip(t.columns,widths):c.width=Inches(w)
        for i,txt in enumerate(headers):t.rows[0].cells[i].text=txt
        for row in rows:
            cells=t.add_row().cells
            for i,txt in enumerate(row):cells[i].text=str(txt)
        for j,row in enumerate(t.rows):
            trPr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trPr.append(cant)
            if j==0:
                repeat=OxmlElement('w:tblHeader');trPr.append(repeat)
            for i,c in enumerate(row.cells):
                c.width=Inches(widths[i]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcPr=c._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
                for side in ('top','bottom','left','right'):
                    el=OxmlElement('w:'+side);el.set(qn('w:w'),'85');el.set(qn('w:type'),'dxa');mar.append(el)
                tcPr.append(mar);shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DCE8EF' if j==0 else ('F3F6F8' if j%2==0 else 'FFFFFF'));tcPr.append(shade)
                for para in c.paragraphs:
                    para.paragraph_format.space_after=Pt(2);para.paragraph_format.line_spacing=Pt(14)
                    for run in para.runs:run.font.name=FONT;run.font.size=Pt(10);run.bold=j==0
        return t
    def image(path,width=6.9):
        q=doc.add_paragraph();q.paragraph_format.space_after=Pt(3);q.add_run().add_picture(str(path),width=Inches(width))
    # 1. A defensible, advisor-ready statement of the research question.
    doc.add_heading('잠재 표현 기반 방열판 설계',0)
    p('연구 차별성 및 생성 모델과 CFD 연동을 위한 팀 공유 자료',style='Subtitle')
    p('팀에서 개발하는 생성 모델을 기존 OpenFOAM 해석 및 GP·BO 흐름에 연결하기 위한 작업 기준이다. 형상과 잠재 표현을 어떤 형태로 전달해야 하는지, 현재 예비 결과가 무엇을 보여주는지 정리한다.')
    h('교수님 질문에 대한 답변')
    p('우리의 연구 질문은 다양한 방열판 형상을 표현하는 학습된 잠재 공간에서, 제한된 CFD 평가만으로 좋은 설계를 찾아갈 수 있는가이다. 형상의 평면 배치·연결 구조·높이 분포를 단일 높이맵으로 표현하고, 이를 생성하는 잠재 벡터 z를 GP의 입력이자 BO의 설계변수로 사용한다. 연구의 기여는 이 표현이 서로 다른 구조의 성능 차이와 불확실성을 담아내고, 실제 CFD를 이용한 순차 탐색의 효율을 높이는지 검증하는 데 둔다.')
    h('HeatGen과 비교할 때 구체적으로 달라지는 점')
    table(['항목','HeatGen [1]','우리의 접근'],[
        ['설계 표현','두 핀의 Bézier 제어점 좌표 48개','다양한 높이맵을 복원하는 학습된 z'],
        ['형상 범위','두 핀의 윤곽과 위치를 중심으로 설계','리브·분기·방사·핀 배열·격자 및 높이 변화'],
        ['탐색 방식','대리모델의 gradient로 diffusion 생성 유도','GP의 평균·불확실성으로 다음 CFD 형상을 선택하는 BO 계획'],
        ['현재 근거','논문에서 제시한 생성 및 최적화 결과','48건 CFD 및 적격 42건의 z 기반 예측 검증']
    ],[.86,2.78,3.42])
    p('잠재 공간 최적화와 VAE·BO 결합은 다른 설계 분야에도 선행 연구가 있다 [2]. 따라서 “생성 모델을 사용한다” 또는 “잠재 표현을 사용한다”만을 신규성으로 주장하지 않는다. 우리 문제에서 형상 표현의 범위, 제한된 CFD 예산, 불확실성을 이용한 실제 탐색 효과를 함께 입증해야 한다.')
    p('현재 모델도 여섯 종류의 절차적 형상으로 학습되어 있어 그 분포의 영향을 받는다. 임의의 모든 3D 형상이나 전역 최적해를 확보했다는 의미는 아니다. BO 성능 개선 실험은 아직 수행 전이다.',bold=True)
    # 2. Concrete geometry contract.
    page('CFD에 전달할 형상 규격')
    p('현재 해석기가 받는 형상은 3D 복셀 덩어리가 아니라, 각 픽셀이 바닥판 위 고체의 높이를 나타내는 단일 채널 2D 높이맵이다. 팀의 모델 구조는 자유롭게 선택하되 최종 출력은 아래 규격에 맞춘다.')
    table(['항목','전달 기준'],[
        ['배열','float32 높이맵 H. 배치 저장은 (N, 1, R, R), 단일 파일은 (R, R). 모든 값은 유한한 0~1.'],
        ['해상도','현재 48건은 R=64. 새 형상 전달은 R=256을 우선 기준으로 하고 R=128도 지원한다. 기존 64 배열을 확대해도 형상 정보가 새로 생기지는 않는다.'],
        ['물리적 범위','평면 20×20 mm, 바닥판 위 높이 0~10 mm. h=10H mm. 바닥판은 해석 측에서 별도로 추가한다.'],
        ['좌표 방향','H[row=y, col=x]. x가 공기 흐름 방향이며 그림에서는 왼쪽→오른쪽이다. 뒤집기·회전 여부를 임의로 바꾸지 않는다.'],
        ['게이팅','현재 기준은 H<0.05를 0으로 만든다. H≥0.05는 원래 높이를 유지한다. 샘플별 min-max 정규화는 하지 않는다.'],
        ['격자 변환','현재 수직 간격 0.5 mm에 맞춰 높이를 반올림한다. 실해석 형상은 gated 출력에 이 양자화를 적용한 결과다.'],
        ['고체의 의미','h>0인 픽셀은 바닥판부터 해당 높이까지 찬 기둥이다. h=0은 핀이 없다는 뜻이며 바닥판에 구멍이 생기는 것은 아니다.']
    ],[1.05,6.01])
    h('표현 가능한 구조')
    p('직선·곡선 핀, 분기형·방사형 리브, 서로 떨어진 핀 배열, 격자형 구조, 위치마다 높이가 다른 구조를 사용할 수 있다. 평면 마스크가 여러 조각으로 나뉘어도 각 조각이 공통 바닥판에 붙으므로 반드시 하나로 연결할 필요는 없다.')
    h('현재 표현에서 다루지 않는 구조')
    p('아래가 비어 있는 다리, 오버행, 내부에 수평 터널이 있는 구조는 한 픽셀에 높이 하나만 저장하는 방식으로 표현되지 않는다. 이런 구조가 필요하면 형상 표현과 격자 생성기를 함께 바꿔야 한다.')
    p('얇은 핀과 좁은 틈은 선택한 평면 격자에서 사라지거나 붙지 않는지 확인한다. 초기 검토에는 폭·간격이 3셀 이상인 형상을 권장한다. 이는 격자 해상도에 대한 작업 기준이며 제작 가능성이나 격자 독립성을 보장하는 수치는 아니다. R=256에서 3셀은 약 0.234 mm이다.')
    # 3. Latent dimension and interface.
    page('잠재 표현과 모델 전달 방식')
    h('잠재 벡터는 128차원을 우선 기준으로 사용')
    p('현재 AE는 z∈R¹²⁸을 출력하며, GP는 표준화한 128개 성분을 그대로 사용한다. 높이맵 해상도 R과 잠재 차원 d는 별개이므로 256×256 출력을 만들면서도 z는 128차원으로 유지할 수 있다. 현재 관측된 예측 성능을 재현하기 위해 우선 d=128을 기준으로 연동한다.')
    table(['선택','현재 판단'],[
        ['d=128','이미 CFD 결과와 연결해 검증한 기준 모델. 먼저 같은 전달 규격으로 연결한다.'],
        ['d=32 또는 64','새 모델에서 압축 정도를 비교할 후보. 재구성된 형상과 GP 예측을 함께 보고 선택한다. 현재 최적 차원이라고 입증된 값은 없다.'],
        ['현재 z를 PCA 4차원으로 압축','예측력이 낮아졌다. 이는 4개 선형 주성분의 한계이며, 32·64차원 AE를 새로 학습한 결과를 대신하지 않는다.']
    ],[1.7,5.36])
    h('같은 z가 같은 해석 형상을 가리켜야 함')
    p('고정된 모델에서 동일한 z와 조건은 동일한 높이맵을 만들어야 한다. stochastic 생성 모델이라면 sampling seed·조건·step 수를 고정해 기록한다. BO가 바꿀 입력 z와 나머지 고정 조건을 분명히 나눈다. 단순히 중간 feature만 뽑고 그 feature에서 형상을 다시 만들 수 없는 구조는 현재 z→형상→CFD 연결에 바로 사용할 수 없다.')
    table(['전달 파일','최소 내용'],[
        ['z.npy','(N, d) 배열. 각 행의 sample_id가 높이맵과 정확히 대응한다.'],
        ['heightmaps_raw.npy','(N, 1, R, R) 생성기 원출력. 0~1 범위와 정규화 규칙을 명시한다.'],
        ['heightmaps_gated.npy','동일 샘플의 gate 적용 출력. gate=0.05 또는 변경한 정확한 규칙을 명시한다.'],
        ['manifest.json','sample_id, 모델 버전·체크포인트 hash, d, R, 물리 크기, gate, 좌표 방향, seed·조건 및 파일 hash.'],
        ['모델과 실행 예제','고정 체크포인트, 필요한 전처리, decode(z, 조건) 실행 코드와 재현용 z 몇 개. 새로운 형상도 해석 가능한 경로가 필요하다.']
    ],[1.72,5.34])
    p('모델이나 decoder가 바뀌면 동일한 z도 다른 형상이 될 수 있다. 기존 CFD 라벨을 새 z에 그대로 붙이지 않는다. 기존에 실제 해석한 형상이 보존되는지 확인한 후 대응을 다시 정한다.')
    # 4. Validation protocol.
    page('48개 CFD 예비 실험과 교차검증')
    p('기존 10개를 유지하고 38개를 추가해, 6개 형상 그룹에서 각 8개씩 총 48개를 평가했다. 각 형상은 CPU에서 정상상태 외부 반복 1,000회로 고정했다. 최종 안정화 기준을 만족하지 않은 6개를 제외하여 GP 입력은 42개이다.')
    table(['그룹','통과','기준 미달'],[
        ['평행 리브 / 곡선 리브','각 8개','0개'],['분기형 리브','6개','2개'],['방사형 핀','4개','4개'],['핀 배열 / 변형 격자','각 8개','0개']
    ],[3.46,1.8,1.8])
    h('6 fold가 아니라 42개에 대한 LOO 교차검증')
    p('Leave-one-out에서는 42개 중 1개의 CFD 결과를 제외하고 나머지 41개로 GP를 학습한 뒤 제외한 1개를 예측한다. 이를 42번 반복한다. 매번 학습 데이터만으로 목표값 정규화와 GP hyperparameter 탐색을 다시 수행했다. 입력 변환은 CFD 라벨 없이 준비한 12,000개 형상 pool에서 고정했다.')
    p('“6개”는 형상 그룹 수이다. 그룹 하나를 통째로 제외하는 6-fold 또는 leave-one-family-out 평가는 수행하지 않았다. 따라서 아래 결과는 현재 여섯 그룹 안에서의 예측 근거이며, 전혀 새로운 형상 그룹에 대한 일반화 검증은 아니다.',bold=True)
    table(['128차원 z GP','전체 42개 LOO RMSE','전체 LOO R²','순위상관'],[
        ['바닥 최고온도','3.857°C','0.750','0.881'],['압력차','0.198 Pa','0.799','0.916']
    ],[1.9,2.0,1.55,1.61])
    h('데이터를 늘렸을 때 개선되었는가')
    p('동일한 신규 적격 형상 32개에서, 기존 10개로 미리 고정한 예측과 확장 데이터의 LOO 예측을 비교했다. 확장 LOO는 평가 대상 1개를 제외한 41개로 학습한다.')
    table(['동일 신규 32개','기존 10개 GP','확장 LOO GP'],[
        ['최고온도 RMSE / 순위상관','8.073°C / 0.593','3.834°C / 0.854'],
        ['압력차 RMSE / 순위상관','0.384 Pa / 0.672','0.182 Pa / 0.897']
    ],[2.7,2.18,2.18])
    p('공유할 결론은 “현재 형상 분포에서 z만으로 열·유동 성능을 예측할 신호가 확인되었다”이다. BO를 실행해 최적화 성능을 검증한 결과는 아직 아니다.')
    # 5. Predictive uncertainty.
    page('GP 불확실성의 예비 검증')
    p('저장된 held-out 예측 평균과 표준편차로 PICP와 Gaussian predictive NLL을 계산했다. 학습용 marginal likelihood가 아니라, 제외한 실제 CFD 값을 예측분포가 얼마나 잘 설명하는지 평가한 NLL이다. 표준편차에는 GP의 추정 noise variance가 포함된다.')
    table(['동일 신규 32개','최고온도 기존 → 확장','압력차 기존 → 확장'],[
        ['95% PICP','100% → 96.9%','100% → 96.9%'],
        ['평균 predictive NLL','3.468 → 2.546','0.406 → -0.547'],
        ['95% 구간 평균 전체 폭','29.88°C → 16.06°C','1.792 Pa → 0.709 Pa'],
        ['예측 σ와 절대오차 순위상관','0.272 → 0.314','0.554 → 0.636']
    ],[2.45,2.3,2.31])
    p('PICP는 실제 값이 예측구간 안에 들어오는 비율이다. 목표 95% 구간에 신규 32개 중 31개가 들어왔다. NLL은 같은 목표변수에서 낮을수록 좋으며, 온도와 압력처럼 단위가 다른 목표의 NLL 숫자를 직접 비교하지 않는다 [3].')
    h('해석')
    p('확장 모델은 예측구간을 줄이면서 포함률을 유지했고 NLL도 개선됐다. 압력차는 예측 불확실성이 큰 형상에서 실제 오차도 커지는 경향이 더 뚜렷하다. 온도는 중간 확률 구간을 다소 넓게 잡으며, 형상별 오차 크기를 구분하는 능력은 압력차보다 약하다.')
    table(['확장 모델 전체 42개 LOO','최고온도','압력차'],[
        ['95% PICP','41/42 = 97.6%','40/42 = 95.2%'],
        ['평균 predictive NLL','2.581','-0.520'],
        ['95% 구간 평균 전체 폭','15.76°C','0.704 Pa']
    ],[3.2,1.93,1.93])
    h('현재 결과를 적용할 범위')
    p('불확실성은 관측된 형상 분포 안에서 가능성을 보여준다. 신규 평가 32개에서는 한 사례가 약 3.1%p이므로 포함률을 정밀한 보정 성능으로 단정하지 않는다. 미수렴 6개와 학습 분포 밖의 새 구조에 대해서는 이 수치를 적용하지 않는다. 불확실성의 예측력 확인과 BO로 실제 성능을 개선했다는 주장은 구분한다.')
    p('현재 GP는 128개 축별 length scale을 따로 추정하지 않고, 하나의 isotropic Matérn 5/2 length scale을 사용한다. 소수 데이터로 128차원 ARD가 검증되었다는 의미는 아니다.')
    # 6. Baseline planning, deliberately no live partial performance numbers.
    page('비교 대상과 결과 정리 계획')
    p('비교 형상 6건의 파이프라인을 실행 중이다. 이 문서에는 완성되지 않은 성능값을 넣지 않는다. 계산 종료 후 최고온도, 압력차, 열저항 및 수렴 여부를 같은 조건에서 정리한다.')
    table(['비교 형상','역할'],[
        ['HeatGen 초기 유선형 핀 2개','공개된 저자 초기 제어점 사용. 최적화 완료 형상이나 HeatGen 방법 전체의 재현은 아니다.'],
        ['직선 판핀 6개','상용 압출형 방열판에서 쓰는 기본 형식 [4].'],
        ['원형 핀 정렬 배열 / 엇갈림 배열','같은 단면에서 배치의 영향을 비교하는 기본 형식 [5].'],
        ['타원형 핀 엇갈림 배열','주 흐름에 긴 축을 맞춘 유선형 단면 비교 [5].'],
        ['우리 DOE 형상 9846','현재 약 500 mm³ 재료량에서 좋은 결과를 낸 핀 배열. 기존 형상을 보존해 새 격자에서 재계산.']
    ],[2.45,4.61])
    h('현재 비교 조건')
    p('핀 부피는 약 489.5 mm³로 맞췄으며 실제 격자 부피 차이는 0.04% 미만이다. 설계 공간 20×20 mm, 높이 상한 10 mm, 공통 바닥판·덕트, 공기 25°C와 입구 1 m/s, 입력열 1.2 W를 사용한다. 평면 256×256, 수직 0.5 mm의 동일 격자 설정으로 각 1,000회 계산한다.')
    p('HeatGen 초기 두 핀은 윤곽 비율과 상대 배치를 보존해 평면 크기를 함께 조정하고 높이 10 mm를 부여했다. 이는 원본 좌표에서 출발한 공통 조건 비교이다. 기존 64×64 DOE 수치와 새 256×256 수치를 섞어 직접 순위를 매기지 않는다.')
    h('최종 비교에서 보완할 사항')
    p('직선 판핀과 핀 배열도 개수·간격·두께를 조정해 좋은 설계를 비교 대상으로 선정해야 한다. 이번은 각 형식의 초기 비교이다. 고정 입구 속도에서 최고온도와 압력차를 함께 제시하고, 최종적으로 동일 압력손실 한도 또는 동일 유동 동력 조건의 비교 기준을 정한다.')
    p('상용 제품 후보 ATS maxiFLOW는 제조사 자료를 찾았지만 세부 CAD를 확보하지 못해 계산에서 제외했다 [6]. 카탈로그 열저항은 현재의 덕트·바닥판·열원 조건과 달라 직접 우열 판정에 사용하지 않는다.')
    h('결과가 나오면 추가할 표')
    table(['형상','최고온도','압력차','열저항','수렴 판정'],[['6개 비교 형상','계산 후 입력','계산 후 입력','계산 후 입력','계산 후 입력']],[2.0,1.25,1.25,1.25,1.31])
    # 7. Handoff and provenance.
    page('역할 분담과 근거 자료')
    h('팀원에게 요청할 첫 전달물')
    p('생성 모델 측에서는 여러 형태가 포함된 z와 대응 높이맵, 고정 decoder, 전처리·게이팅 규칙을 전달한다. 먼저 소수 샘플로 좌표 방향과 물리 크기, 동일 z의 재현성, 격자 변환 후 형상이 일치하는지 확인한 뒤 초기 DOE를 구성한다.')
    p('CFD·최적화 측에서는 게이팅·격자화된 실제 형상, 체적, 해석 조건, 수렴 이력과 최고온도·압력차를 sample_id로 연결한다. 이후 적격 데이터를 GP에 추가하고, BO가 제안한 z를 다시 decoder와 CFD로 보내는 순차 탐색을 수행한다.')
    p('새 생성 모델의 잠재 공간이 현재 AE와 다르면 이번 42개 GP를 그대로 이전하지 않는다. 현재 결과는 파이프라인의 가능성을 보여주는 예비 근거로 사용하고, 새 모델의 z와 실제 해석 형상의 대응을 먼저 확정한다.')
    h('문헌 및 원본 형상')
    link('[1] Keramati et al. HeatGen — 두 Bézier 핀의 48차원 표현과 guided diffusion','https://arxiv.org/html/2511.09578v1')
    link('HeatGen 저자 공개 저장소 — 초기 제어점과 데이터 생성 코드','https://github.com/hkeramat/HeatGen/tree/main/data')
    link('[2] Nakano and Sasaki. Compumag 2025 — VAE 잠재 공간에서 BO를 수행한 설계 선행 사례','https://www.compumag.org/Proceedings/2025_Naples/Compumag2025/USB_up/WP2A-10-353.pdf')
    link('[3] Ferianc et al. UAI 2021 Supplement B.1 — Gaussian predictive NLL 정의','https://proceedings.mlr.press/v161/ferianc21a/ferianc21a-supp.pdf')
    link('[4] Boyd — 상용 알루미늄 압출 방열판 형식','https://www.boydcorp.com/thermal/air-cooling/heat-sinks/aluminum-extrusion-profiles.html')
    link('[5] ATS — Heat Sink Selection Methodology','https://www.qats.com/cms/wp-content/uploads/2013/09/Qpedia_Dec10_HS-Selection-Application.pdf')
    link('[6] ATS-50190B-C1-R0 — 상용 maxiFLOW 제조사 데이터시트','https://www.qats.com/DataSheet/ATS-50190B-C1-R0')
    h('프로젝트 내부 재현 근거')
    p('수치 원본: outputs/doe48_1000_20261110/doe_analysis.json 및 gp_loo_predictions.csv. 불확실성 계산: 같은 폴더의 uncertainty_audit/metrics.json. 형상·수렴 기록: manifest.json, convergence_audit.json 및 각 run의 실제 CFD 필드.')
    p('형상 변환 규칙: scripts/make_heightmap_case.py. GP 검증: scripts/pilot_gp.py와 analyze_doe48.py. 불확실성 평가: scripts/evaluate_doe48_uncertainty.py. 비교 대상: outputs/heatgen_baselines_256_20261110/manifest.json.')
    p('기준 시점은 2026년 11월 10일이며, DOE48 완료 결과와 현재 확정된 비교 입력을 사용했다. 비교 형상의 성능 결과는 완료 후 별도 업데이트한다.',style='Caption')
    doc.core_properties.title='잠재 표현 기반 방열판 설계 팀 공유 자료'
    doc.core_properties.subject='연구 차별성 형상 인터페이스 잠재 차원 CFD GP 검증'
    doc.core_properties.author='EDO 프로젝트'
    target=OUT/'EDO_team_handoff_20261110.docx';doc.save(target)
    (OUT/'document_provenance.json').write_text(json.dumps({'source_analysis':str(BATCH/'doe_analysis.json'),'n_total':48,'n_eligible':42,'matched_new':32,'validation':'LOO, not 6-fold','comparison_results':'pending_not_included','output':str(target)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)

if __name__=='__main__':main()
