import { execFileSync } from 'node:child_process'
import { copyFileSync, readFileSync, writeFileSync } from 'node:fs'

// Always ship the matching source and licences of this self-contained browser application.
copyFileSync('../LICENSE', 'dist/LICENSE.txt')
const notices = [
  ...['three','react','react-dom','scheduler'].map(n => 'node_modules/' + n + '/LICENSE'),
  ...['unbounded','manrope'].map(n => 'src/interface/fonts/' + n + '-LICENSE.txt')
]
writeFileSync('dist/NOTICES.txt', notices.map(file => file+'\n\n'+readFileSync(file,'utf8')).join('\n'))
execFileSync('tar', ['-czf', 'dist/source.tar.gz', '-C', '..', 'LICENSE',
  'frontend/package.json', 'frontend/package-lock.json', 'frontend/tsconfig.public.json',
  'frontend/vite.public.ts', 'frontend/scripts/public-source.mjs', 'frontend/src/interface'])
