
import sys

def generate_hello_world_cpp(user_objective):
    generated_code = """
#include <iostream>

int main() {
    std::cout << "Hello, World!" << std::endl;
    return 0;
}
"""
    return generated_code

def main():
    user_objective = "Generate Hello World in C++"
    generated_code = generate_hello_world_cpp(user_objective)
    print(generated_code)
    return 0

if __name__ == "__main__":
    sys.exit(main())
