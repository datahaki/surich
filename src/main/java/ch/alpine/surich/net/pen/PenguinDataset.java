// code by jph
package ch.alpine.surich.net.pen;

import ch.alpine.surich.net.ColumnMarker;
import ch.alpine.surich.net.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;
import ch.alpine.tensor.qty.Unit;

public enum PenguinDataset {
  INSTANCE;

  public enum Column implements ColumnMarker {
    species,
    island,
    bill_length,
    bill_depth,
    flipper_length,
    body_mass,
    sex,
    year
  }

  public final DatasetBuilder builder;

  private PenguinDataset() {
    Tensor tensor = Import.of("ch/alpine/surich/net/pen/penguins.csv");
    builder = DatasetBuilder.of(tensor);
    builder.encode(Column.species);
    builder.encode(Column.island);
    builder.setUnit(Column.bill_length, Unit.of("mm"));
    builder.rescale(Column.bill_length);
    builder.setUnit(Column.bill_depth, Unit.of("mm"));
    builder.rescale(Column.bill_depth); // bill_depth_mm
    builder.setUnit(Column.flipper_length, Unit.of("mm"));
    builder.rescale(Column.flipper_length); // flipper_length_mm
    builder.setUnit(Column.body_mass, Unit.of("g"));
    builder.rescale(Column.body_mass); // body_mass_g
    builder.encode(Column.sex); // sex
    builder.rescale(Column.year); // year
  }

  static void main() {
    IO.println(INSTANCE.builder.columns() + " " + Column.values().length);
    // IO.println(INSTANCE.builder);
    // IO.println(MatrixForm.of(INSTANCE.builder.extract(2, 3, 4, 5)));
  }
}
