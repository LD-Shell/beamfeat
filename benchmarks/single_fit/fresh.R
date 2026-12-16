# Export an explicitly requested partition only. The last column is y.
args <- commandArgs(trailingOnly = TRUE)
part <- switch(args[1],
  development = list(
    attitude=datasets::attitude[c(2:7, 1)],
    Rubber=MASS::Rubber[c("hard", "tens", "loss")]
  ),
  validation = list(
    stormer=MASS::stormer[c("Viscosity","Wt","Time")],
    gilgais=MASS::gilgais,
    cloth=boot::cloth
  ),
  final = list(
    stackloss=datasets::stackloss,
    Cars93=MASS::Cars93[c("EngineSize","Horsepower","RPM","Wheelbase",
                          "Width","Weight","MPG.city","MPG.highway","Price")],
    fgl=MASS::fgl[c("Na","Mg","Al","Si","K","Ca","Ba","Fe","RI")],
    attenu=datasets::attenu[c("event","mag","dist","accel")],
    whiteside=transform(MASS::whiteside,Insul=as.numeric(Insul)-1)[c("Insul","Temp","Gas")],
    MathAchSchool=as.data.frame(nlme::MathAchSchool)[c("Size","MEANSES","DISCLIM","PRACAD")],
    nlschools=transform(MASS::nlschools, class=as.numeric(class))[c("class","IQ","GS","SES","lang")]
  ),
  stop("unknown partition")
)
for (name in names(part)) {
  frame <- na.omit(part[[name]])
  stopifnot(all(vapply(frame, is.numeric, logical(1))))
  write.csv(frame, file.path(args[2], paste0(name, ".csv")), row.names = FALSE)
}
