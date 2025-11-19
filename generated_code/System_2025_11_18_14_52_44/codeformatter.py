
import subprocess
import sys

def format_code(generated_code):
    try:
        formatted_code = subprocess.check_output(['python', '-m', 'autopep8', '--stdin'], input=generated_code.encode()).decode()
    except FileNotFoundError:
        print("Python was not found; run without arguments to install from the Microsoft Store, or disable this shortcut from Settings > Apps > Advanced app settings > App execution aliases.")
        sys.exit(1)
    return formatted_code

def main(generated_code):
    formatted_code = format_code(generated_code)
    print(formatted_code)

if __name__ == "__main__":
    generated_code = """
for i in range(10):
    print(i)
"""
    main(generated_code)
