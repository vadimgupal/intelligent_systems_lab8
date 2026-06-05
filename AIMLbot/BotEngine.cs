using AIMLbot;
using AIMLbot.Utils;
using System.Collections.Concurrent;

public sealed class BotEngine
{
    private readonly Bot _bot;
    private readonly ConcurrentDictionary<long, User> _users = new();

    public BotEngine()
    {
        _bot = new Bot();
        _bot.loadSettings();

        var loader = new AIMLLoader(_bot);
        _bot.isAcceptingUserInput = false;
        loader.loadAIML(_bot.PathToAIML);
        _bot.isAcceptingUserInput = true;
    }

    public string Chat(long telegramUserId, string telegramFirstName, string text)
    {
        var user = _users.GetOrAdd(telegramUserId, id =>
        {
            var u = new User(id.ToString(), _bot);
            // имя из Telegram сразу кладём, чтобы бот мог обращаться
            u.Predicates.addSetting("userName", string.IsNullOrWhiteSpace(telegramFirstName) ? "друг" : telegramFirstName);
            u.Predicates.addSetting("last_symbol", "UNKNOWN");
            return u;
        });


        var request = new Request(text, user, _bot);
        var result = _bot.Chat(request);
        return result.Output;
    }

    public void SetLastSymbol(long telegramUserId, string symbol)
    {
        if (_users.TryGetValue(telegramUserId, out var user))
            user.Predicates.addSetting("last_symbol", symbol);
    }
}
