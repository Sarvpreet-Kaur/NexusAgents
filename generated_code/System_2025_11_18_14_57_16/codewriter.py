```python
import os
from datetime import datetime

class CppCompiler:
    def compile(self, code):
        return code

class CodeWriter:
    def __init__(self, compiler):
        self.compiler = compiler

    def write(self, compiled_code):
        file_path = f"compiled_code_{datetime.now().strftime('%Y%m%d%H%M%S')}.cpp"
        with open(file_path, "w") as file:
            file.write(compiled_code)
        return file_path

def main(compiled_code):
    compiler = CppCompiler()
    code_writer = CodeWriter(compiler)
    file_path = code_writer.write(compiled_code)
    os.system(f"g++ {file_path} -o output")
    print(file_path)

if __name__ == "__main__":
    compiled_code = """int main() { 
        return 0; 
    }"""
    main(compiled_code)
```