import fs from 'node:fs/promises';
import {Presentation,PresentationFile,FileBlob} from '@oai/artifact-tool';

const p=await PresentationFile.importPptx(await FileBlob.load('C:/Users/fatih/Desktop/breathcomm_app/proposal/PreLab_Proposal_BreathComm.pptx'));
await fs.writeFile('C:/Users/fatih/Desktop/breathcomm_app/proposal/.revision-build/inspect.json',JSON.stringify(await p.inspect({kind:'slide,textbox,shape,image,table,notes',maxChars:1000000}),null,2));
console.log('slides',p.slides.items.length);
console.log('shapeCollection',Object.getOwnPropertyNames(Object.getPrototypeOf(p.slides.items[2].shapes)));
console.log('notes',Object.getOwnPropertyNames(Object.getPrototypeOf(p.slides.items[2].speakerNotes ?? {})));
const b=await p.export({format:'png',montage:true,scale:.5});
await fs.writeFile('C:/Users/fatih/Desktop/breathcomm_app/proposal/.revision-build/before.png',new Uint8Array(await b.arrayBuffer()));


