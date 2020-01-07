# Слои
EasyCNTK имеет несколько стандартных слоев, а так же позволяет создавать свои собственные. Перечень стандартных слоев:
1. Dense
2. Flatten
3. Dropout
4. Convolution2D
5. Pooling2D
6. Residual2
7. BatchNormalization
8. LSTM
9. SelfStabilization

Для использования собственных слоев необходимо реализовать абстрактный класс [Layer](https://github.com/StanislavGrigoriev/EasyCNTK/blob/master/Source/EasyCNTK/Layers/Layer.cs).
### Пример реализации слоя Flatten
Flatten разворачивает выходной тензор в вектор (плоское представление).
```csharp
public sealed class Flatten : Layer
{
    public override Function Create(Function input, DeviceDescriptor device)
    {
        int newDim = input.Output.Shape.Dimensions.Aggregate((d1, d2) => d1 * d2);
        return CNTKLib.Reshape(input, new int[] { newDim });
    }

    public override string GetDescription()
    {
        return "Flatten";
    }
}
```