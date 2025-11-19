
import subprocess
import os

def compile_cpp_code(generated_code):
    with open('temp.cpp', 'w') as f:
        f.write(generated_code)
    compiled_code = subprocess.check_output(['g++', '-o', 'temp.exe', 'temp.cpp'])
    with open('temp.exe', 'rb') as f:
        compiled_code = f.read()
    os.remove('temp.cpp')
    try:
        os.remove('temp.exe')
    except FileNotFoundError:
        pass
    return compiled_code

def main(generated_code):
    compiled_code = compile_cpp_code(generated_code)
    return compiled_code

if __name__ == "__main__":
    generated_code = """int main() { 
        return 0; 
    }"""
    compiled_code = main(generated_code)
    print(compiled_code)
