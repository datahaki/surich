package ch.alpine.subfit.red;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subfit.DatasetBuilder;

class RedDatasetTest {
  @Test
  void test() {
    DatasetBuilder builder = RedDataset.INSTANCE.builder;
    int columns = builder.columns();
    assertEquals(columns, 12);
    int distinctCount = builder.distinctCount(RedDataset.QUALITY_INDEX);
    assertEquals(distinctCount, 6);
  }
}
