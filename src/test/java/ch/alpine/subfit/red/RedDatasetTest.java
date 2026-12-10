// code by jph
package ch.alpine.subfit.red;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;

import org.junit.jupiter.api.Test;

import ch.alpine.subfit.DatasetBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.red.Tally;

class RedDatasetTest {
  @Test
  void test() {
    DatasetBuilder builder = RedDataset.INSTANCE.builder;
    int columns = builder.columns();
    assertEquals(columns, 12);
    int distinctCount = builder.distinctCount(RedDataset.QUALITY_INDEX);
    assertEquals(distinctCount, 6);
    Map<Tensor, Long> map = Tally.of(builder.single(RedDataset.QUALITY_INDEX));
    assertEquals(map.get(RealScalar.of(4)), 53);
  }
}
