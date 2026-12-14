const path = require('node:path');
const fs = require('node:fs');
const dir = path.resolve(__dirname,'../封锁游戏-协作版/封锁游戏-协作版');
const read = name => fs.readFileSync(path.join(dir,name),'utf8').replace(/^\uFEFF/,'');
const engine = require(path.join(dir,'engine.js'));
module.exports = {dir,read,engine};
