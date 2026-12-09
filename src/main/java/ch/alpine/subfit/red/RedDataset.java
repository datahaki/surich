// code by jph
package ch.alpine.subfit.red;

import ch.alpine.subfit.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

enum RedDataset {
  INSTANCE;

  public final DatasetBuilder builder;
  public static final int QUALITY_INDEX = 11;
  public static final int QUALITY_NUMEL = 11;

  
  private RedDataset() {
    Tensor tensor = Import.of("ch/alpine/subfit/red/winequality-red.csv");
    builder = DatasetBuilder.of(tensor);
    // Wine cultivar,Alcohol,Malic acid,Ash,Alcalinity of ash,Magnesium,Total phenols,
    // Flavanoids,Nonflavanoid phenols,Proanthocyanins,Color intensity,Hue,OD280/OD315 of diluted wines,Proline
    int last = builder.columns() - 1;
    for (int i = 0; i < last; ++i)
      builder.rescale(i);
    builder.encode(last);
  }
}
