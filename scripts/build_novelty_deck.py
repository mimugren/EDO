from pathlib import Path
p=Path('scripts/team_visual_deck.mjs')
s=p.read_text(encoding='utf-8-sig')
needle="let s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 기반"
insert="""let s=p.slides.add();s.background.fill='#ffffff';txt(s,'기존 연구가 다룬 범위',65,32,1100,65,42,'#142d40',true);
txt(s,'HeatGen',70,140,330,55,32,'#20746d',true);txt(s,'두 Bézier 핀',70,200,330,45,26);txt(s,'형상·위치 최적화',70,245,330,45,23);img(s,'base',50,310,370,260);
txt(s,'잠재 공간 BO · CoBO',470,140,400,55,32,'#20746d',true);txt(s,'분자·수식의 z 탐색',470,205,400,45,26);txt(s,'z와 성능의 관계를 학습',470,250,400,45,23);txt(s,'x  →  z  →  x',515,355,350,65,38,'#142d40',true);txt(s,'분자 / 수식',550,420,260,40,22);
txt(s,'방열판 잠재 생성',890,140,350,55,32,'#20746d',true);txt(s,'AE 압축 + 조건부 생성',890,205,350,45,25);txt(s,'2D·3D 형상 생성',890,250,350,45,23);txt(s,'형상 → z → 형상',900,355,330,65,34,'#142d40',true);txt(s,'INVERT 과제 보고서',900,420,330,40,22);
txt(s,'각각 다른 문제와 범위에서 검증 · 형상의 구조적 범위와 BO 탐색 범위는 별도 질문',65,610,1150,40,22);
txt(s,'HeatGen: arxiv.org/abs/2511.09578  |  CoBO: arxiv.org/abs/2310.20258  |  INVERT: osti.gov/servlets/purl/2523947',65,670,1150,25,14);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'연구 질문: 형상의 자유도를 어떻게 넓힐까',65,32,1140,65,42,'#142d40',true);
txt(s,'학습 형상',90,150,280,45,27,'#142d40',true);txt(s,'생성 가능한 형상 공간',460,150,390,45,27,'#142d40',true);txt(s,'BO가 찾는 구조',930,150,300,45,27,'#142d40',true);
img(s,'rep',40,220,370,190);txt(s,'→',405,270,70,65,46);txt(s,'다양한 배치',485,220,330,45,29,'#20746d',true);txt(s,'새 연결 · 새로운 조합',485,280,375,45,29,'#20746d',true);txt(s,'높이 변화',485,340,330,45,29,'#20746d',true);txt(s,'→',855,270,70,65,46);txt(s,'z',1000,225,110,90,65,'#20746d',true);txt(s,'↓ Decoder',940,330,270,45,27);txt(s,'CFD 평가',940,395,270,45,27);
txt(s,'핵심 가설',75,510,180,45,28,'#20746d',true);txt(s,'학습 데이터의 단순 변형을 넘어 서로 다른 구조를 탐색하는 z',75,560,1120,50,29,'#142d40',true);
txt(s,'검증: 학습 형상과 차이 · 구조의 다양성 · 같은 CFD 예산에서 성능',75,650,1100,35,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 기반"""
assert needle in s
s=s.replace(needle,insert,1).replace('team_visual.pptx','team_visual_novelty.pptx')
Path('scripts/team_visual_novelty.mjs').write_text(s,encoding='utf-8')
