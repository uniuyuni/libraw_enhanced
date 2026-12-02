// Read-only evaluation helper. Uses the same installed LibRaw as ShadeWave.
// No modifications to libraw_enhanced or to RAW files are needed.
#include <libraw/libraw.h>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  LibRaw raw;
  int err = raw.open_file(argv[1]);
  if (!err) err = raw.unpack();
  if (err) {
    std::cerr << libraw_strerror(err) << '\n';
    return 1;
  }
  const auto &s = raw.imgdata.sizes;
  const auto &c = raw.imgdata.color;
  const auto &id = raw.imgdata.idata;
  if (!(id.filters == 9 || id.filters >= 1000) ||
      raw.imgdata.rawdata.ioparams.fuji_width) {
    std::cerr << "Evaluation helper supports rectangular Bayer and X-Trans only\n";
    return 1;
  }
  const int period = id.filters == 9 ? 6 : 2;
  const int phase_offset = period * 65536;
  std::cout << "{\"top_margin\":" << s.top_margin
            << ",\"left_margin\":" << s.left_margin
            << ",\"height\":" << s.height << ",\"width\":" << s.width
            << ",\"flip\":" << s.flip
            << ",\"white\":" << c.maximum << ",\"black\":" << c.black
            << ",\"period\":" << period << ",\"cblack\":[";
  for (int ch = 0; ch < 4; ++ch) std::cout << (ch ? "," : "") << c.cblack[ch];
  std::cout << "],\"raw_pattern\":[";
  for (int y = 0; y < period; ++y) {
    std::cout << (y ? ",[" : "[");
    for (int x = 0; x < period; ++x) {
      // COLOR addresses the visible mosaic. Convert absolute raw coordinates
      // to that system; a multiple of the period keeps arguments nonnegative
      // even for sensors with large margins, without changing the CFA phase.
      int ch = raw.COLOR(y + phase_offset - s.top_margin, x + phase_offset - s.left_margin);
      if (ch == 3) ch = 1;
      std::cout << (x ? "," : "") << ch;
    }
    std::cout << "]";
  }
  std::cout << "]}\n";
  return 0;
}
