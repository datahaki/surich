// code by jph
package ch.alpine.surich.net.wine;

import ch.alpine.surich.net.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

public enum WineDataset {
  INSTANCE;

  public final DatasetBuilder builder;

  private WineDataset() {
    Tensor tensor = Import.of("ch/alpine/surich/net/wine/wines.csv");
    builder = DatasetBuilder.of(tensor);
    // Wine cultivar,Alcohol,Malic acid,Ash,Alcalinity of ash,Magnesium,Total phenols,Flavanoids,Nonflavanoid phenols,Proanthocyanins,Color
    // intensity,Hue,OD280/OD315 of diluted wines,Proline
    builder.encode(0);
    for (int i = 1; i < builder.columns(); ++i)
      builder.rescale(i);
  }
}
