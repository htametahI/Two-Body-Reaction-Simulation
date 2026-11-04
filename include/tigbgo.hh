#ifndef TIGBGO_HH
#define TIGBGO_HH 

#include "G4VSensitiveDetector.hh"
#include "globals.hh"
#include <vector>

class G4HCofThisEvent; 
class G4Step; 
class G4TouchableHistory; 

class TigBGO : public G4VSensitiveDetector {
  public:
    TigBGO(const G4String &name, const std::vector<std::pair<G4LogicalVolume*, G4int>> &volumes);
    void Initialize(G4HCofThisEvent *) override;
    G4bool ProcessHits(G4Step *, G4TouchableHistory *) override;
    void EndOfEvent(G4HCofThisEvent *) override;

  private:
    struct Hit {
      G4double edep = 0.0;
      G4double tFirst = DBL_MAX;
    };

    std::unordered_map<const G4LogicalVolume*, G4int> fCloverOf;
    std::map<G4int, Hit> fHits; // keyed by detNum
};

#endif