using NeuralNetwork1;

public static class Trainer
{
    public static void TrainAndSave(BaseNetworkMedia net, MediaSamplesSet data, int epoches, double acceptableError, bool parallel, string modelPath)
    {
        net.TrainOnDataSet(data, epoches, acceptableError, parallel);

        // ВАЖНО: тут зависит от твоей реализации сети
        // У тебя должно быть что-то типа Save/Serialize
        // Пример:
        // net.Save(modelPath);

        // Если у тебя нет Save — скажи, как именно у тебя хранятся веса (в StudentNetworkMedia/AccordNetMedia),
        // и я дам точный код под твою реализацию.
    }
}
