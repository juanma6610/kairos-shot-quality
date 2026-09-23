import acbkit


source = acbkit.fetch()              # network, once
acbkit.convert(source, cache)        # disk → disk, once
game=acbkit.load_game(3242)
#Therefore my 1st step is to load a game and transform it into a class

shots=acb.load_shots
turnovers=acb.load_turnovers()
#For each major event in the game be able to retrieve them by calling the functions 

#Do i want it this way?? 
shot = game.shots.row(0)

w=game.window(shot, before=2.0,after=0.5)
home, away, pitch = acbkit.to_floodlight(w)

from floodlight.models.geometry import NearestOpponentModel
model = NearestOpponentModel(); model.fit(home, away)