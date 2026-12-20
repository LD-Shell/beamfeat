# Only load the real panel requested for this stage. Last column is y.
args <- commandArgs(trailingOnly = TRUE)
panel <- switch(args[1],
  development = list(
    faithful = datasets::faithful[c("eruptions", "waiting")],
    LifeCycleSavings = datasets::LifeCycleSavings[c("pop15", "pop75", "dpi", "ddpi", "sr")],
    cats = MASS::cats[c("Bwt", "Hwt")],
    ethanol = lattice::ethanol[c("C", "E", "NOx")]
  ),
  validation = list(
    USJudgeRatings = datasets::USJudgeRatings,
    quakes = datasets::quakes[c("lat", "long", "depth", "mag", "stations")],
    survey = MASS::survey[c("Wr.Hnd", "NW.Hnd", "Pulse", "Age", "Height")],
    mcycle = MASS::mcycle[c("times", "accel")],
    swiss = datasets::swiss[c(2:6, 1)]
  ),
  final = list(
    crabs = MASS::crabs[c("FL", "RW", "CL", "CW", "BD")],
    airquality = datasets::airquality[c("Solar.R", "Wind", "Temp", "Ozone")],
    UScereal = MASS::UScereal[c("protein", "fat", "sodium", "fibre", "carbo", "sugars", "potassium", "calories")],
    rock = datasets::rock,
    trees = datasets::trees,
    snails = MASS::snails[c("Exposure", "Rel.Hum", "Temp", "Deaths")],
    painters = MASS::painters[c("Composition", "Drawing", "Colour", "Expression")],
    topo = MASS::topo
  ),
  stop("unknown stage")
)
for (name in names(panel)) {
  frame <- na.omit(panel[[name]])
  stopifnot(all(vapply(frame, is.numeric, logical(1))))
  write.csv(frame, file.path(args[2], paste0(name, ".csv")), row.names = FALSE)
}
