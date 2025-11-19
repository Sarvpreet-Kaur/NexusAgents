```python
import sys

class CodeGenerator:
    def __init__(self, user_objective):
        self.user_objective = user_objective

    def generate_code(self):
        if self.user_objective == 'Hello World in C++':
            return '''
#include <iostream>
int main() {
    std::cout << "Hello, World!" << std::endl;
    return 0;
}
'''
        else:
            return 'Unsupported objective'

def main():
    user_objective = 'Hello World in C++'
    generator = CodeGenerator(user_objective)
    generated_code = generator.generate_code()
    # exec(generated_code)  # This line is commented out because C++ code cannot be executed directly in Python

if __name__ == '__main__':
    main()
    sys.exit(0)
```