// 保持标准 Node 脚本的参数布局，签名链接仅经 stdin 传入。
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [cli, out] = process.argv.slice(2);
const url = fs.readFileSync(0, 'utf8').trim();
process.argv.splice(1, process.argv.length - 1, cli, 'xiaohongshu', 'download', url,
                    '--output', out, '--window', 'background', '--trace', 'off', '-f', 'json');
await import(pathToFileURL(cli).href);
