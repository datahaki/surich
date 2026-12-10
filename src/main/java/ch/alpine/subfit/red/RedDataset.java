// code by jph
package ch.alpine.subfit.red;

import ch.alpine.subfit.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.Import;

enum RedDataset {
  INSTANCE;

  public final DatasetBuilder builder;
  public static final int QUALITY_INDEX = 11;
  public static final int QUALITY_NUMEL = 11;

  private RedDataset() {
    Tensor tensor = Import.of("ch/alpine/subfit/red/winequality-red.csv");
    builder = DatasetBuilder.of(tensor);
    int last = Integers.requireEquals(builder.columns() - 1, QUALITY_INDEX);
    for (int i = 0; i < last; ++i) {
      // builder.clipQuantile(i, 0.02);
      // builder.rescale(i);
      builder.equalizeHistogram(i);
    }
  }
}
