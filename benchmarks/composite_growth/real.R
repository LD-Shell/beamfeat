out <- commandArgs(trailingOnly=TRUE)[[1]]
# Each row is used once per split. Order the tails on the first predictor.
panels <- list(
  city = boot::bigcity[c("u", "x")],
  frets = boot::frets[c("l1","b1","l2","b2")],
  nuclear = boot::nuclear[c("cap","date","t1","t2","cum.n","cost")],
  road = MASS::road[c("drivers","popden","rural","temp","fuel","deaths")],
  cabbages = MASS::cabbages[c("HeadWt","VitC")],
  urine = MASS::GAGurine[c("Age","GAG")]
)
for (name in names(panels)) {
  d <- na.omit(panels[[name]])
  stopifnot(all(vapply(d,is.numeric,logical(1))))
  write.csv(d,file.path(out,paste0(name,".csv")),row.names=FALSE)
}
