// code by jph
package ch.alpine.subfit.pen;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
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
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.nrm.Vector2Norm;

/** purpose of demo:
 * from mixed type data (island, ..., sex)
 * to predict both: penguin species (category 0, 1, or 2) and weight */
@ReflectionMarker
class PenguinSpxDemo extends BaseNetDemo {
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
            datasetBuilder.extract(1, 2, 3, 4, 6), //
            datasetBuilder.extract(Column.species, Column.body_mass)); // species and mass
      }

      @Override
      public NetModelData createNetModelData() {
        int vi = datasetBuilder.distinctCount(Column.island); // island
        NetLayer fi = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vi));
        NetLayer fn = IdentityLayer.INSTANCE;
        NetLayer netLayer = NetChain.join( //
            new TakeListLayer(1, 4), //
            SlicedLayer.of(fi, fn), //
            new Flatten1Layer(), //
            optLinearChain.create(vi + 4, 4), //
            new TakeListLayer(3, 1));
        // TODO bad API design
        NetModel m1 = NetModels.softmax_argMax(IdentityLayer.INSTANCE);
        NetModel m2 = new NetModel(SingletonLayer.VectorToScalar, SquaredErrorLoss.INSTANCE);
        NetModel netModel = NetModels.output(netLayer, List.of(m1, m2));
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
        Tensor y = TensorMap.of(Vector2Norm::of, ypred.subtract(ydata));
        Show show = new Show("error");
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
    new PenguinSpxDemo().runStandalone();
  }
}
