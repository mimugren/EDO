import fs from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const root = fileURLToPath(new URL('../', import.meta.url));
const runtime = join(homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs');
const { Presentation, PresentationFile } = await import(pathToFileURL(runtime).href);
const out=root + 'outputs/team_visual_20261110'; await fs.mkdir(out,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
function txt(s,t,x,y,w,h,size=30,color='#142d40',bold=false){let q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=t;q.text.style={fontFamily:'Malgun Gothic',fontSize:size,color,bold};}
function img(s,path,x,y,w,h){s.images.add({blob:new Uint8Array(awaitBytes[path]),contentType:'image/png',fit:'contain',position:{left:x,top:y,width:w,height:h}})}
const files=['shapes_with_results.png','gp_matched_comparison.png','uncertainty_audit/uncertainty_calibration.png'];let awaitBytes={};for(const f of files)awaitBytes[f]=await fs.readFile(root + 'outputs/doe48_1000_20261110/'+f);awaitBytes.rep=await fs.readFile(root + 'outputs/team_visual_20261110/representative.png');awaitBytes.bars=await fs.readFile(root + 'outputs/team_visual_20261110/gp_bars.png');awaitBytes.base=await fs.readFile(root + 'outputs/heatgen_baselines_256_20261110/baseline_geometries.png');
awaitBytes.heatgen=await fs.readFile(root + 'outputs/heatgen_original_coordinates_20261110/initial_geometry.png');let s=p.slides.add();s.background.fill='#ffffff';txt(s,'기존 연구가 다룬 범위',65,32,1100,65,42,'#142d40',true);
txt(s,'HeatGen',70,140,330,55,32,'#20746d',true);txt(s,'두 Bézier 핀',70,200,330,45,26);txt(s,'형상·위치 최적화',70,245,330,45,23);img(s,'heatgen',50,295,370,280);
txt(s,'잠재 공간 BO · CoBO',470,140,400,55,32,'#20746d',true);txt(s,'분자·수식의 z 탐색',470,205,400,45,26);txt(s,'z와 성능의 관계를 학습',470,250,400,45,23);txt(s,'x  →  z  →  x',515,355,350,65,38,'#142d40',true);txt(s,'분자 / 수식',550,420,260,40,22);
txt(s,'방열판 잠재 생성',890,140,350,55,32,'#20746d',true);txt(s,'AE 압축 + 조건부 생성',890,205,350,45,25);txt(s,'2D·3D 형상 생성',890,250,350,45,23);txt(s,'형상 → z → 형상',900,355,330,65,34,'#142d40',true);txt(s,'INVERT 과제 보고서',900,420,330,40,22);
txt(s,'각각 다른 문제와 범위에서 검증 · 형상의 구조적 범위와 BO 탐색 범위는 별도 질문',65,610,1150,40,22);
txt(s,'HeatGen: arxiv.org/abs/2511.09578  |  CoBO: arxiv.org/abs/2310.20258  |  INVERT: osti.gov/servlets/purl/2523947',65,670,1150,25,14);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'연구 질문: 형상의 자유도를 어떻게 넓힐까',65,32,1140,65,42,'#142d40',true);
txt(s,'학습 형상',90,150,280,45,27,'#142d40',true);txt(s,'생성 가능한 형상 공간',460,150,390,45,27,'#142d40',true);txt(s,'BO가 찾는 구조',930,150,300,45,27,'#142d40',true);
img(s,'rep',40,220,370,190);txt(s,'→',405,270,70,65,46);txt(s,'다양한 배치',485,220,330,45,29,'#20746d',true);txt(s,'새 연결 · 새로운 조합',485,280,375,45,29,'#20746d',true);txt(s,'높이 변화',485,340,330,45,29,'#20746d',true);txt(s,'→',855,270,70,65,46);txt(s,'z',1000,225,110,90,65,'#20746d',true);txt(s,'↓ Decoder',940,330,270,45,27);txt(s,'CFD 평가',940,395,270,45,27);
txt(s,'핵심 가설',75,510,180,45,28,'#20746d',true);txt(s,'학습 데이터의 단순 변형을 넘어 서로 다른 구조를 탐색하는 z',75,560,1120,50,29,'#142d40',true);
txt(s,'검증: 학습 형상과 차이 · 구조의 다양성 · 같은 CFD 예산에서 성능',75,650,1100,35,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 기반 형상 생성과 CFD 연계',65,38,1100,65,42,'#142d40',true);txt(s,'BO가 z를 선택',90,200,300,45,26);txt(s,'z',155,280,150,85,70,'#20746d',true);txt(s,'→',320,278,100,80,56);txt(s,'Decoder',425,245,360,95,58,'#20746d',true);txt(s,'→',790,278,90,80,56);txt(s,'높이맵',910,245,270,70,48,'#142d40',true);txt(s,'128개 실수',105,390,200,44,24);txt(s,'팀에서 전달할 모델',440,390,320,44,27,'#20746d',true);txt(s,'256 × 256 × 1',910,390,300,44,25);txt(s,'z → Decoder → 구조 → CFD',320,550,700,65,35,'#142d40',true);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'AE 형상과 CFD 결과',60,25,1000,60,40,'#142d40',true);img(s,'rep',35,145,1210,420);txt(s,'형상 다양성·재료량을 고려해 48개 선정 → CFD 1,000회 → 수렴·안정화 기준을 통과한 42개 사용',75,665,1000,35,20);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 z로 GP 예측 가능 → BO 탐색의 기반',60,25,1100,60,40,'#142d40',true);img(s,'bars',35,105,1210,515);txt(s,'동일 신규 32개 · 기존 10개 모델 vs 41개 학습 LOO',70,650,1120,38,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'GP 불확실성',60,25,1000,60,40,'#142d40',true);img(s,'uncertainty_audit/uncertainty_calibration.png',40,90,1200,535);txt(s,'42개 LOO · 95% 구간 포함률: 온도 97.6% / 압력차 95.2%',70,650,1120,35,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'비교 형상: 동일 재료량',60,25,1100,60,40,'#142d40',true);img(s,'base',130,88,1020,555);txt(s,'HeatGen 초기 좌표 · 기존 DOE · 판핀 · 원형 및 타원 핀',70,650,1150,35,21);txt(s,'CFD 계산 중',955,35,260,40,23,'#b15b20',true);
for(let i=0;i<p.slides.items.length;i++){let b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(`${out}/slide-${i+1}.png`,new Uint8Array(await b.arrayBuffer()));}await (await PresentationFile.exportPptx(p)).save(`${out}/team_visual_novelty.pptx`);console.log(out);
