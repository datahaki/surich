// code by jph
package ch.alpine.subfit.pen;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.DatasetBuilder;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subfit.pen.PenguinDataset.Column;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.SlicedLayer;
import ch.alpine.subnet.lay.emb.IdentityLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.str.Flatten1Layer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.lay.str.TakeListLayer;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.red.Mean;
import ch.alpine.tensor.sca.Abs;

/** purpose of demo:
 * from mixed type data (species, island, ..., sex)
 * to predict penguin weight */
@ReflectionMarker
class PenguinWeightDemo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    private final DatasetBuilder datasetBuilder = PenguinDataset.INSTANCE.builder;
    public final OptLinearChain optLinearChain = new OptLinearChain();

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent {
      final TrainingData trainingData;

      public InnerComponent() {
        super(seed);
        // assignment of random labels to points
        trainingData = new TrainingData( //
            datasetBuilder.extract(0, 1, 2, 3, 4, 6), //
            datasetBuilder.single(Column.body_mass));
      }

      @Override
      public NetModelData createNetModelData() {
        // using binary encoding, i.e. 0 or 1 for male/female
        int vs = datasetBuilder.distinctCount(Column.species);
        int vi = datasetBuilder.distinctCount(Column.island);
        NetLayer fs = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vs));
        NetLayer fi = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vi));
        NetLayer fn = IdentityLayer.INSTANCE;
        NetModel netModel = new NetModel(NetChain.join( //
            new TakeListLayer(1, 1, 4), //
            SlicedLayer.of(fs, fi, fn), //
            new Flatten1Layer(), //
            optLinearChain.create(vs + vi + 4, 1), //
            SingletonLayer.VectorToScalar), SquaredErrorLoss.INSTANCE);
        return new NetModelData(netModel, () -> trainingData);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(1);
        Tensor xdata = trainingData.xdata();
        Tensor ydata = trainingData.ydata();
        Tensor ypred = TensorMap.of(netLayer::forward, xdata);
        Tensor x = Range.of(0, xdata.length());
        Tensor y = ypred.subtract(ydata);
        Tensor eperc = SI.PERCENT.unitConvert(Mean.ofVector(y.maps(Abs.FUNCTION))).maps(DecimalForm._1);
        Show show = new Show("error " + eperc);
        show.add(ListDiscretePlot.of(x, y));
        show.render_autoIndent(graphics, list.get(0));
      };
    }
  }

  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new InnerComponentSupplier();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new PenguinWeightDemo().runStandalone();
  }
}
