const fs=require('node:fs'),path=require('node:path');
const src=name=>fs.readFileSync(path.join(__dirname,name),'utf8').replace(/\r\n/g,'\n');
const weights=JSON.parse(src('../model.json'));
if(weights.planner!=='beam') throw Error('Advisor requires the beam planner');
const version='1.1.0';
const worker=['"use strict";const module={};',src('rules.js'),'const game=module.exports;',
  src('tactics.js'),src('beam.js'),src('agent.js'),'const weights='+JSON.stringify(weights)+';',src('hint-worker.js')].join('\n');
const app=src('hints.js').replace('/*GENERATION*/',weights.generation)
  .replace('/*ENGINE_SOURCE*/',()=>JSON.stringify(worker));
const base='https://raw.githubusercontent.com/Aletheiar/BlockadeZero/main/BlockadeZero.user.js';
const metadata=`// ==UserScript==
// @name         BlockadeZero · 封锁游戏推荐点位
// @namespace    https://github.com/Aletheiar/BlockadeZero
// @version      ${version}
// @description  第 ${weights.generation} 代本地推荐与赛后复盘。默认手动，可选自动落子或自动确认回合，Esc 停止。
// @match        https://blockade-grid15.zhangshunhan2536.chatgpt.site/*
// @homepageURL  https://github.com/Aletheiar/BlockadeZero
// @updateURL    ${base}
// @downloadURL  ${base}
// @grant        none
// @sandbox      raw
// @run-at       document-idle
// @noframes
// @license      MIT
// ==/UserScript==
`;
fs.writeFileSync('BlockadeZero.user.js',metadata+'\n/*\n'+src('../LICENSE')+'\n*/\n'+app.trimEnd()+'\n');
console.log('Built BlockadeZero.user.js',version);
