for script in ('experiment','stats','extra','solve','adaptive','verify','charts'):
 exec(compile(open(script+'.py').read(),script,'exec'))
