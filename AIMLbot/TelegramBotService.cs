using NeuralNetwork1;
using System.Drawing;
using Telegram.Bot;
using Telegram.Bot.Polling;
using Telegram.Bot.Types;
using Telegram.Bot.Types.Enums;

public sealed class TelegramBotService
{
    private readonly TelegramBotClient _client;
    private readonly BotEngine _engine;
    private readonly RecognizerService _recognizer;

    public TelegramBotService(string token, BotEngine engine, RecognizerService recognizer)
    {
        _client = new TelegramBotClient(token);
        _engine = engine;
        _recognizer = recognizer;
    }

    public async Task RunAsync(CancellationToken ct)
    {
        var receiverOptions = new ReceiverOptions
        {
            AllowedUpdates = Array.Empty<UpdateType>()
        };

        _client.StartReceiving(
            HandleUpdateAsync,
            HandleErrorAsync,
            receiverOptions,
            ct
        );


        var me = await _client.GetMe(ct);
        Console.WriteLine($"Bot started: @{me.Username}");
    }

    private async Task HandleUpdateAsync(ITelegramBotClient bot, Update update, CancellationToken ct)
    {
        if (update.Type != UpdateType.Message) return;

        var msg = update.Message!;
        if (msg.From == null) return;

        long userId = msg.From.Id;
        string firstName = msg.From.FirstName ?? "друг";

        // 1) ТЕКСТ
        if (msg.Type == MessageType.Text)
        {
            Console.WriteLine("text");
            var text = msg.Text ?? "";

            if (text.StartsWith("/start", StringComparison.OrdinalIgnoreCase))
                text = "/START";

            var answer = _engine.Chat(userId, firstName, text);
            await bot.SendMessage(msg.Chat.Id, answer, cancellationToken: ct);
            return;
        }

        // 2) ФОТО -> распознали -> выставили last_symbol -> ответили AIML-ом
        if (msg.Type == MessageType.Photo)
        {
            Console.WriteLine("photo");
            try
            {
                var photo = msg.Photo![^1]; // самое большое
                var file = await bot.GetFile(photo.FileId, ct);

                using var ms = new MemoryStream();
                await bot.DownloadFile(file.FilePath!, ms, ct);
                ms.Position = 0;

                using var bmp = new Bitmap(ms);

                MediaSymbol sym = _recognizer.PredictSymbol(bmp);
                if (sym == MediaSymbol.Undef)  // или как у тебя называется "не определено"
                {
                    await bot.SendMessage(
                        msg.Chat.Id,
                        "Не смог распознать символ 😔\n" +
                        "Пришли, пожалуйста, картинку крупнее, без лишнего фона и ближе к центру. " +
                        "Лучше: чёрный символ на белом фоне.",
                        cancellationToken: ct
                    );
                    return;
                }

                string aimlSym = RecognizerService.SymbolToAiml(sym);

                Console.WriteLine($"PREDICT: sym={sym}, aimlSym='{aimlSym}'");

                string inputToAiml = $"ОБРАЗ {aimlSym}";
                Console.WriteLine($"AIML IN: '{inputToAiml}'");

                _engine.SetLastSymbol(userId, aimlSym);

                // три варианта ответа:
                // (а) просто сказать что распознали
                // (б) дернуть AIML "ОБРАЗ PLAY" чтобы он рассказал
                // (в) и то и другое

                string answer = _engine.Chat(userId, firstName, $"ОБРАЗ {aimlSym}");
                Console.WriteLine($"AIML OUT: '{answer}'");
                await bot.SendMessage(msg.Chat.Id, answer, cancellationToken: ct);
            }
            catch (Exception ex)
            {
                await bot.SendMessage(msg.Chat.Id, "Не смог распознать изображение 😔 Попробуй крупнее и без фона.", cancellationToken: ct);
                Console.WriteLine(ex);
            }
        }
    }

    private Task HandleErrorAsync(ITelegramBotClient bot, Exception exception, CancellationToken ct)
    {
        Console.WriteLine(exception.ToString());
        return Task.CompletedTask;
    }
}
