"""CMakeLists.txt still lists test programs whose sources were moved to unused-code_20261120-1727.zip on 20 Nov 2026,
so CMake can no longer generate the build. Wrap every build_exec(...) block whose first source file is missing in
if(EXISTS <file>) ... endif(), so the build simply skips it (nothing else changes). A backup is kept.
Usage: python3 tests/guard_cmake_tests.py"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
F = HERE / 'CMakeLists.txt'
shutil.copy(F, HERE / 'CMakeLists.txt.before-guard')
text = F.read_text()

out, pos, wrapped = [], 0, []
for m in re.finditer(r'build_exec\s*\((.*?)\n?\)', text, flags=re.S):
    block = m.group(0)
    src = re.search(r'\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^"\s]+\.cc)', block)
    if src and not (HERE / src.group(1)).exists():
        out.append(text[pos:m.start()])
        out.append(f'if(EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/{src.group(1)}")\n{block}\nendif()')
        wrapped.append(src.group(1))
        pos = m.end()
out.append(text[pos:])
F.write_text(''.join(out))
print('wrapped', len(wrapped), 'missing test programs:', ', '.join(wrapped))
