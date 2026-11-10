export const samples=[
 {id:'demo-1',subject:'Biology',question:'Which organelle is primarily responsible for producing ATP during cellular respiration?',choices:['The nucleus','The mitochondrion','The Golgi apparatus','The ribosome'],answerIndex:1,explanation:'Mitochondria produce most of a eukaryotic cell’s ATP through aerobic cellular respiration. Their inner membrane houses the electron transport chain and ATP synthase. The nucleus stores DNA, the Golgi apparatus processes proteins, and ribosomes build proteins.'},
 {id:'demo-2',subject:'Mathematics',question:'A jacket costs $80 and is on sale for 25% off. What is the sale price?',choices:['$20','$55','$60','$75'],answerIndex:2,explanation:'25% of $80 is $20. Subtract the discount from the original price: $80 − $20 = $60.'},
 {id:'demo-3',subject:'Earth science',question:'What causes the seasons on Earth?',choices:['Changes in Earth’s distance from the Sun','The Moon’s gravitational pull','The tilt of Earth’s axis as it orbits the Sun','Changes in the Sun’s energy output'],answerIndex:2,explanation:'Earth’s axis is tilted about 23.4 degrees. As Earth orbits the Sun, each hemisphere receives different angles and durations of sunlight. More direct sunlight and longer days produce summer.'},
 {id:'demo-4',subject:'Language',question:'Which sentence uses “affect” correctly?',choices:['The rain will affect our plans.','The rain had a strong affect.','The affect was immediate.','What was the affect of the rain?'],answerIndex:0,explanation:'“Affect” is usually a verb meaning to influence. “Effect” is usually a noun meaning a result. Here, the rain influences our plans, so “affect” is the right verb.'},
 {id:'demo-5',subject:'Computer science',question:'Which data structure follows the first-in, first-out (FIFO) principle?',choices:['Stack','Queue','Binary tree','Hash table'],answerIndex:1,explanation:'A queue removes items in the same order they were added, like people waiting in line. A stack follows last-in, first-out instead.'},
 {id:'demo-6',subject:'Mathematics',question:'If a fair six-sided die is rolled once, what is the probability of rolling an even number?',choices:['1/6','1/3','1/2','2/3'],answerIndex:2,explanation:'The even outcomes are 2, 4, and 6: three favorable outcomes out of six equally likely outcomes. Therefore, the probability is 3/6 = 1/2.'}
];
export function parseCSV(text){
 const rows=[];let row=[],field='',quoted=false;
 for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++;}else if(!quoted&&field.length){throw Error('CSV has a misplaced quotation mark.');}else quoted=!quoted;}else if(c===','&&!quoted){row.push(field);field='';}else if((c==='\n'||c==='\r')&&!quoted){if(c==='\r'&&text[i+1]==='\n')i++;row.push(field);if(row.some(v=>v.trim()))rows.push(row);row=[];field='';}else field+=c;}
 if(quoted)throw Error('CSV has an unclosed quotation mark.');row.push(field);if(row.some(v=>v.trim()))rows.push(row);
 if(rows.length<2)throw Error('Add a header row and at least one question.');const headers=rows.shift().map(v=>v.replace(/^\uFEFF/,'').trim().toLowerCase());
 return rows.map((r,i)=>{if(r.length!==headers.length)throw Error(`CSV row ${i+2} has ${r.length} columns; expected ${headers.length}. Quote any text that contains commas.`);return Object.fromEntries(headers.map((h,j)=>[h,r[j]]));});
}
export function normalizeQuestions(input){
 const list=Array.isArray(input)?input:input?.questions;
 if(!Array.isArray(list)||!list.length)throw Error('Use a non-empty array of questions, or an object with a questions array.');
 if(list.length>2000)throw Error('Please upload no more than 2,000 questions at a time.');
 return list.map((q,i)=>{const fail=msg=>{throw Error(`Question ${i+1}: ${msg}`);};if(!q||typeof q!=='object')fail('must be an object.');
 const question=String(q.question??'').trim(),subject=String(q.subject||'General').trim(),explanation=String(q.explanation??'').trim();
 let choices=q.choices??q.options;if(!choices)choices=['a','b','c','d','e','f'].map(k=>q[k]??q[k.toUpperCase()]).filter(v=>v!==undefined&&String(v).trim()!=='');
 if(!Array.isArray(choices)||choices.length<2||choices.length>6)fail('include 2–6 choices.');
 choices=choices.map(c=>String(c??'').trim());if(choices.some(c=>!c||c.length>1000))fail('each choice must contain 1–1,000 characters.');
 if(new Set(choices).size!==choices.length)fail('choices must be distinct.');if(!question||question.length>4000)fail('question must contain 1–4,000 characters.');if(!explanation||explanation.length>8000)fail('explanation must contain 1–8,000 characters.');if(subject.length>80)fail('subject must be 80 characters or fewer.');
 let answerIndex=q.answerIndex;
 if(answerIndex===undefined){const a=String(q.answer??q.correctAnswer??'').trim();answerIndex=/^[A-F]$/i.test(a)?a.toUpperCase().charCodeAt(0)-65:choices.indexOf(a);}
 if(!Number.isInteger(answerIndex)||answerIndex<0||answerIndex>=choices.length)fail('set answer to a choice letter (A–F), or answerIndex to a zero-based integer.');
 return {question,subject,choices,answerIndex,explanation};});
}
