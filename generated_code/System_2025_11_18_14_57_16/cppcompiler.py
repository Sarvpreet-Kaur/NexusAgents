```python
import subprocess
import os

def compile_cpp_code(generated_code):
    with open('temp.cpp', 'w') as f:
        f.write(generated_code)
    subprocess.run(['g++', '-o', 'compiled_code.exe', 'temp.cpp'])
    with open('compiled_code.exe', 'rb') as f:
        compiled_code = f.read()
    os.remove('temp.cpp')
    os.remove('compiled_code.exe')
    return compiled_code

def main(generated_code):
    compiled_code = compile_cpp_code(generated_code)
    return compiled_code

if __name__ == "__main__":
    generated_code = """
    #include <iostream>
    int main() {
        std::cout << "Hello, World!" << std::endl;
        return 0;
    }
    """
    compiled_code = main(generated_code)
    # print(compiled_code)
```