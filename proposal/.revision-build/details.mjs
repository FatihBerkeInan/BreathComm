import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('C:/Users/fatih/Desktop/breathcomm_app/proposal/PreLab_Proposal_BreathComm.pptx'));
console.log('frame',p.slides.items[0].frame);
for(let i=0;i<11;i++) console.log(i+1,p.slides.items[i].shapes.items.map(s=>({id:s.id,name:s.name,text:s.text.toString().slice(0,80),pos:s.position})), 'images',p.slides.items[i].images.items.length);
console.log('images methods',Object.getOwnPropertyNames(Object.getPrototypeOf(p.slides.items[2].images)));
