using System.Drawing;

namespace NeuralNetwork1
{
    public sealed class RecognizerService
    {
        private readonly BaseNetworkMedia _net;
        private readonly int _imgSize;
        private readonly byte _threshold;
        private readonly int _padding;

        public RecognizerService(BaseNetworkMedia net, int imgSize, byte threshold, int padding)
        {
            _net = net;
            _imgSize = imgSize;
            _threshold = threshold;
            _padding = padding;
        }

        public MediaSymbol PredictSymbol(Bitmap bmp)
        {
            double[] input = ImagePreprocessor.PreprocessToVectorSmart(bmp, _imgSize, _threshold, _padding);

            var sample = new MediaSample(input, classesCount: 5, MediaSymbol.Undef);
            _net.Predict(sample);                 // важно: у BaseNetworkMedia должен быть Predict(MediaSample)
            return sample.recognizedClass;
        }

        public static string SymbolToAiml(MediaSymbol s) => s switch
        {
            MediaSymbol.Play => "PLAY",
            MediaSymbol.Stop => "STOP",
            MediaSymbol.Pause => "PAUSE",
            MediaSymbol.Rewind => "REWIND",
            MediaSymbol.Forward => "FORWARD",
            _ => "UNKNOWN"
        };
    }
}
