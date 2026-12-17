// code by jph
package ch.alpine.subfit.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.fig.plt.Plot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.ErrorType;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptFourier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.api.ScalarTensorFunction;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.itp.BSplineFunctionString;
import ch.alpine.tensor.itp.LinearInterpolation;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class Interp1FourierDemo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public static final Clip DOMAIN = Clips.absoluteOne();
    public Integer variability = 5;
    public Integer samples = 30;
    public final OptFourier optFourier = new OptFourier();
    public final OptLinearChain optLinearChain = new OptLinearChain();
    public ErrorType errorType = ErrorType.SQUARED;

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
      final ScalarUnaryOperator truth;
      final TrainingData validateData;

      public InnerComponent() {
        super(seed);
        Tensor disY = RandomVariate.of(NormalDistribution.standard(), randomGenerator, variability);
        ScalarTensorFunction stf = BSplineFunctionString.of(3, disY);
        ScalarUnaryOperator lin = LinearInterpolation.of(Clips.positive(variability - 1));
        truth = s -> (Scalar) stf.apply(lin.apply(DOMAIN.rescale(s)));
        validateData = get();
      }

      @Override
      public TrainingData get() {
        Tensor xdata = RandomVariate.of(UniformDistribution.of(DOMAIN), randomGenerator, samples);
        Tensor ydata = xdata.maps(truth);
        return new TrainingData(xdata, ydata);
      };

      @Override
      public NetModelData createNetModelData() {
        NetLayer netLayer = NetChain.join( //
            SingletonLayer.ScalarToVector, //
            optFourier.create(1), //
            optLinearChain.create(optFourier.d_out(), 1), //
            SingletonLayer.VectorToScalar);
        NetModel netModel = new NetModel(netLayer, errorType.lossFunction);
        return new NetModelData(netModel, this);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(1);
        Clip eval = Clips.operator(RealScalar.of(1.05)::multiply).apply(DOMAIN);
        Show show = new Show("interpolation");
        show.add(Plot.of(truth, eval)).setLabel("truth");
        show.add(Plot.of(s -> (Scalar) netLayer.forward(s), eval)).setLabel("gelu");
        Tensor xdata = validateData.xdata();
        Tensor ydata = validateData.ydata();
        show.add(ListPlot.of(xdata, ydata));
        show.render_autoIndent(graphics, list.get(0));
      }
    }
  }

  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new InnerComponentSupplier();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new Interp1FourierDemo().runStandalone();
  }
}
