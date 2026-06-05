using NeuralNetwork1;
using System.Drawing;

internal class Program
{
    private const int ImgSize = 64;
    private const byte Threshold = 170;
    private const int Padding = 5;

    private const int ClassesCount = 5;

    private static string LoadTokenFromEnvFile()
    {
        if (!File.Exists(".env"))
            return "";

        foreach (var line in File.ReadAllLines(".env"))
        {
            if (line.StartsWith("TELEGRAM_TOKEN="))
                return line.Substring("TELEGRAM_TOKEN=".Length).Trim();
        }
        return "";
    }

    static async Task Main()
    {
        Directory.SetCurrentDirectory(AppContext.BaseDirectory);

        string token = LoadTokenFromEnvFile();

        int[] structure = new[] { 4096, 256, 64, 5 };

        BaseNetworkMedia net = ChooseAndPrepareNetwork(structure);

        var engine = new BotEngine();

        var recognizer = new RecognizerService(net, ImgSize, Threshold, Padding);
        
        if (string.IsNullOrWhiteSpace(token))
        {
            Console.WriteLine("Токен не задан → запускаю консольный AIML режим (без Telegram).");
            RunConsole(engine);
            return;
        }

        var svc = new TelegramBotService(token, engine, recognizer);

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        await svc.RunAsync(cts.Token);
        await Task.Delay(-1, cts.Token);
    }

    private static BaseNetworkMedia ChooseAndPrepareNetwork(int[] structure)
    {
        string netFile = "net.bin";
        string csvFile = Path.Combine("Data", "train_media.csv");

        Console.WriteLine("Что делаем?");
        Console.WriteLine("1 — Загрузить обученную сеть из net.bin");
        Console.WriteLine("2 — Обучить заново по существующему Data\\train_media.csv");
        Console.WriteLine("3 — Пересобрать датасет из папки картинок → сохранить Data\\train_media.csv → обучить");
        Console.Write("Выбор (1/2/3): ");
        var choice = (Console.ReadLine() ?? "").Trim();

        if (choice == "1")
        {
            if (!File.Exists(netFile))
                throw new Exception($"Файл {netFile} не найден. Сначала обучи (вариант 2 или 3).");

            Console.WriteLine("Загружаю сеть из net.bin...");
            return StudentNetworkMedia.Load(netFile);
        }

        if (choice == "2")
        {
            if (!File.Exists(csvFile))
                throw new Exception($"Файл {csvFile} не найден. Выбери вариант 3 (сборка датасета).");

            Console.WriteLine("Загружаю датасет из CSV...");
            var set = MediaSamplesSet.Load(csvFile);

            var net = new StudentNetworkMedia(structure);
            TrainAndSave(net, set, netFile);
            return net;
        }

        Console.Write("Путь к папке с датасетом (например DataSet): ");
        string rootDir = (Console.ReadLine() ?? "").Trim();
        if (string.IsNullOrWhiteSpace(rootDir) || !Directory.Exists(rootDir))
            throw new Exception("Папка не найдена.");

        Console.WriteLine("Собираю датасет из папок...");
        var newSet = BuildDatasetFromFolder(rootDir);

        Directory.CreateDirectory("Data");
        Console.WriteLine("Сохраняю новый Data\\train_media.csv ...");
        newSet.Save(csvFile);

        var net2 = new StudentNetworkMedia(structure);
        TrainAndSave(net2, newSet, netFile);
        return net2;
    }

    private static MediaSamplesSet BuildDatasetFromFolder(string rootDir)
    {
        var set = new MediaSamplesSet();

        var classDirs = Directory.GetDirectories(rootDir);
        foreach (var dir in classDirs)
        {
            var folder = Path.GetFileName(dir);
            if (folder.Length < 2) continue;

            if (!int.TryParse(folder.Substring(0, 2), out int classId))
                continue;

            var files = Directory.GetFiles(dir, "*.png");
            foreach (var f in files)
            {
                using var bmp = (Bitmap)Bitmap.FromFile(f);

                double[] input = ImagePreprocessor.PreprocessToVectorSmart(bmp, ImgSize, Threshold, Padding);

                var sample = new MediaSample(input, ClassesCount, (MediaSymbol)classId);
                set.AddSample(sample);
            }
        }

        Console.WriteLine($"Готово. Примеров: {set.Count}");
        return set;
    }

    private static void TrainAndSave(StudentNetworkMedia net, MediaSamplesSet set, string netFile)
    {
        Console.Write("Эпохи (например 200): ");
        int epochs = int.TryParse(Console.ReadLine(), out var e) ? e : 200;

        Console.Write("Допустимая ошибка (например 0.05): ");
        double accErr = double.TryParse(Console.ReadLine(), out var a) ? a : 0.05;

        Console.WriteLine("Обучаю...");
        net.TrainOnDataSet(set, epochs, accErr, parallel: false);

        Console.WriteLine($"точность: {set.TestNetwork(net)}");

        Console.WriteLine("Сохраняю обученную сеть в net.bin...");
        net.Save(netFile);
    }

    private static void RunConsole(BotEngine engine)
    {
        Console.WriteLine("AIML bot запущен. Напиши что-нибудь (exit для выхода).");
        while (true)
        {
            Console.Write("> ");
            var input = Console.ReadLine();
            if (input == null) break;
            if (input.Equals("exit", StringComparison.OrdinalIgnoreCase)) break;

            Console.WriteLine(engine.Chat(0, "друг", input));
        }
    }
}
