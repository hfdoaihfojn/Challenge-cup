const { spawnSync } = require('child_process');
const path = require('path');

const candidates = [];
if (process.env.PYTHON) candidates.push(process.env.PYTHON);
candidates.push(
  'C:/Users/liu/AppData/Local/Programs/Python/Python312/python.exe',
  'C:/Users/liu/Miniconda3-new/python.exe',
  'python'
);
const script = path.join(__dirname, 'build_ppt_from_template.py');
let selected = null;
for (const candidate of candidates) {
  const check = spawnSync(candidate, ['-c', 'import pptx'], { stdio: 'ignore' });
  if (!check.error && check.status === 0) {
    selected = candidate;
    break;
  }
}
if (!selected) {
  console.error('未找到安装了 python-pptx 的 Python。请先运行：python -m pip install python-pptx');
  process.exit(1);
}
const result = spawnSync(selected, [script], { stdio: 'inherit' });
if (result.error) {
  console.error(`无法启动 Python：${result.error.message}`);
  process.exit(1);
}
process.exit(result.status === null ? 1 : result.status);
