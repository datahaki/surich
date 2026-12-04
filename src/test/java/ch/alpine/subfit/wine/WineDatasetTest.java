// code by jph
package ch.alpine.subfit.wine;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subfit.DatasetBuilder;

class WineDatasetTest {
  @Test
  void test() {
    DatasetBuilder datasetBuilder = WineDataset.INSTANCE.builder;
    int cls = datasetBuilder.distinctCount(0);
    assertEquals(cls, 3);
  }
}
