using NeuralNetwork1;
using System.Drawing;

public static class DatasetBuilder
{
    public static MediaSamplesSet BuildFromFolder(string rootDir, int imgSize, byte threshold, int padding, int classesCount)
    {
        var set = new MediaSamplesSet();

        // папки: 00_Play, 01_Stop, ...
        var classDirs = Directory.GetDirectories(rootDir);

        foreach (var dir in classDirs)
        {
            var folder = Path.GetFileName(dir);
            if (folder.Length < 2) continue;

            if (!int.TryParse(folder.Substring(0, 2), out int classId))
                continue;

            foreach (var file in Directory.GetFiles(dir, "*.png"))
            {
                using var bmp = (Bitmap)Bitmap.FromFile(file);

                var v = ImagePreprocessor.PreprocessToVectorSmart(bmp, imgSize, threshold, padding);
                set.AddSample(new MediaSample(v, classesCount, (MediaSymbol)classId));
            }
        }

        return set;
    }
}
