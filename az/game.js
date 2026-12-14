const path = require('node:path');
const fs = require('node:fs');
const dir = path.resolve(process.env.BLOCKADE_DIR||path.join(__dirname,'../封锁游戏-协作版/封锁游戏-协作版'));
const read = name => fs.readFileSync(path.join(dir,name),'utf8').replace(/^\uFEFF/,'');
const engine = !process.env.BLOCKADE_STANDALONE && fs.existsSync(path.join(dir,'engine.js'))
  ? require(path.join(dir,'engine.js')) : require('./rules');
module.exports = {dir,read,engine};
