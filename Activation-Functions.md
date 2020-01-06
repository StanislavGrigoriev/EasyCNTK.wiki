# Функции активации
EasyCNTK имеет несколько стандартных функций активации, а так же позволяет создавать свои собственные.
Перечень стандартных функций активации:
1. Sigmoid
2. HardSigmoid
3. Relu
4. PRelu
5. LeakyReLU
6. SELU
7. ELU
8. Tanh
9. Softmax

Для использования собственных функций активации необходимо реализовать абстрактный класс [ActivationFunction](https://github.com/StanislavGrigoriev/EasyCNTK/blob/master/Source/EasyCNTK/ActivationFunctions/ActivationFunction.cs).
