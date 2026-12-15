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
    doc.add_heading('생성 모델과 CFD 연결',0)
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
    p('z → 형상 → CFD → 최고온도와 압력차\nGP는 z에서 성능을 예측하고, BO는 다음 CFD에 보낼 z를 선택한다.',bold=True)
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
    doc.core_properties.title='잠재 표현 기반 방열판 설계 팀 공유 자료'
    doc.core_properties.subject='연구 차별성 형상 인터페이스 잠재 차원 CFD GP 검증'
    doc.core_properties.author='EDO 프로젝트'
    target=OUT/'EDO_team_handoff_20261110.docx';doc.save(target)
    (OUT/'document_provenance.json').write_text(json.dumps({'source_analysis':str(BATCH/'doe_analysis.json'),'n_total':48,'n_eligible':42,'matched_new':32,'validation':'LOO, not 6-fold','comparison_results':'pending_not_included','output':str(target)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)

if __name__=='__main__':main()
