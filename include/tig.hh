#ifndef TIG_HH
#define TIG_HH 

#include "G4VSensitiveDetector.hh"
#include "globals.hh"
#include <vector>

class G4HCofThisEvent; 
class G4Step; 
class G4TouchableHistory; 

class Tig : public G4VSensitiveDetector {
    public:
        Tig(const G4String &name, 
            const std::vector<G4LogicalVolume*> &crystals,
            const std::vector<G4ThreeVector> &centers); 

        ~Tig() override = default;
        void Initialize(G4HCofThisEvent *) override; 
        G4bool ProcessHits(G4Step * step, G4TouchableHistory *) override; 
        void EndOfEvent(G4HCofThisEvent *) override; 

    private: 
        struct CrystalHit { 
            G4double edep = 0.0; 
            G4double tFirst = DBL_MAX;
            G4ThreeVector sumPos;
        }; 

        std::unordered_map<const G4LogicalVolume*, G4int> fIndexOf;
        std::vector<CrystalHit> fCrystalHits; // size = crystals.size()
        std::vector<G4ThreeVector> fCenters;

}; 

#endif