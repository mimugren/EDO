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
let s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 기반 형상 생성과 CFD 연계',65,38,1100,65,42,'#142d40',true);txt(s,'BO가 z를 선택',90,200,300,45,26);txt(s,'z',155,280,150,85,70,'#20746d',true);txt(s,'→',320,278,100,80,56);txt(s,'Decoder',425,245,360,95,58,'#20746d',true);txt(s,'→',790,278,90,80,56);txt(s,'높이맵',910,245,270,70,48,'#142d40',true);txt(s,'128개 실수',105,390,200,44,24);txt(s,'팀에서 전달할 모델',440,390,320,44,27,'#20746d',true);txt(s,'256 × 256 × 1',910,390,300,44,25);txt(s,'z → Decoder → 구조 → CFD',320,550,700,65,35,'#142d40',true);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'AE 형상과 CFD 결과',60,25,1000,60,40,'#142d40',true);img(s,'rep',35,145,1210,420);txt(s,'형상 다양성·재료량을 고려해 48개 선정 → CFD 1,000회 → 수렴·안정화 기준을 통과한 42개 사용',75,665,1000,35,20);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'잠재 표현 z로 GP 예측 가능 → BO 탐색의 기반',60,25,1100,60,40,'#142d40',true);img(s,'bars',35,105,1210,515);txt(s,'동일 신규 32개 · 기존 10개 모델 vs 41개 학습 LOO',70,650,1120,38,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'GP 불확실성',60,25,1000,60,40,'#142d40',true);img(s,'uncertainty_audit/uncertainty_calibration.png',40,90,1200,535);txt(s,'42개 LOO · 95% 구간 포함률: 온도 97.6% / 압력차 95.2%',70,650,1120,35,21);
s=p.slides.add();s.background.fill='#ffffff';txt(s,'비교 형상: 동일 재료량',60,25,1100,60,40,'#142d40',true);img(s,'base',130,88,1020,555);txt(s,'HeatGen 초기 좌표 · 기존 DOE · 판핀 · 원형 및 타원 핀',70,650,1150,35,21);txt(s,'CFD 계산 중',955,35,260,40,23,'#b15b20',true);
for(let i=0;i<p.slides.items.length;i++){let b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(`${out}/slide-${i+1}.png`,new Uint8Array(await b.arrayBuffer()));}await (await PresentationFile.exportPptx(p)).save(`${out}/team_visual.pptx`);console.log(out);
